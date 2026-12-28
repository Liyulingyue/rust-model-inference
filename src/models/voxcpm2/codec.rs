//! VoxCPM2 AudioVAE. Layout inside the codec is `[time, channels]`.
//! The inference encoder reads the posterior mean. The decoder uses the
//! checkpoint's 48 kHz rate embedding and carries causal state per request.
use crate::core::{
    tensor::{load_f32_tensor, require_tensor_type, GGMLType, TensorSource},
    thread_pool::ComputePool,
};
use crate::models::qwen3::tts::codec::snake::snake1d_inplace;
use crate::ops::{vec_add_into, vec_mad_per_channel_f32};
use convolution::{parallel_rows, Conv, ConvContext, Geometry, Transpose};
use serde_json::{json, Value};

mod convolution;
#[cfg(test)]
mod tests;

const CHANNELS: usize = 64;
const ENCODER_DIM: usize = 128;
const DECODER_DIM: usize = 2048;
const ENCODER_RATES: [usize; 4] = [2, 5, 8, 8];
const DECODER_RATES: [usize; 6] = [8, 6, 5, 2, 2, 2];
const RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
const INPUT_SAMPLES_PER_PATCH: usize = 4 * 640;
const OUTPUT_SAMPLES_PER_FRAME: usize = 1920;
const PATCH_FRAMES: usize = 4;
const SAMPLE_RATE_BINS: [usize; 3] = [20_000, 30_000, 40_000];
// Bound intermediate activation buffers on long inputs and keep the same
// causal state machine for buffered and streaming decoding.
const ENCODER_BATCH: usize = 4 * INPUT_SAMPLES_PER_PATCH;
const DECODER_BATCH: usize = 8 * PATCH_FRAMES * CHANNELS;

pub(super) struct AudioVae {
    encoder: Encoder,
    decoder: Decoder,
}

impl AudioVae {
    pub(super) fn load(source: &dyn TensorSource) -> Result<Self, String> {
        let config = source
            .metadata("voxcpm2.config.json")
            .and_then(|value| value.to_string_val())
            .ok_or("VoxCPM2 AudioVAE requires voxcpm2.config.json")?;
        validate_config(config)?;
        Ok(Self {
            encoder: Encoder::load(source)?,
            decoder: Decoder::load(source)?,
        })
    }

    pub(super) fn encode(&self, pool: &ComputePool, samples: &[f32]) -> Result<Vec<f32>, String> {
        if samples.is_empty()
            || !samples.len().is_multiple_of(INPUT_SAMPLES_PER_PATCH)
            || samples.iter().any(|sample| !sample.is_finite())
        {
            return Err(
                "VoxCPM2 AudioVAE expects finite 16 kHz PCM padded to complete patches".into(),
            );
        }
        let expected = samples.len() / INPUT_SAMPLES_PER_PATCH * PATCH_FRAMES * CHANNELS;
        let mut output = Vec::with_capacity(expected);
        let mut state = EncoderState::default();
        for chunk in samples.chunks(ENCODER_BATCH) {
            output.extend(self.encoder.apply(pool, chunk, &mut state)?);
        }
        if output.len() != expected || output.iter().any(|value| !value.is_finite()) {
            return Err("VoxCPM2 AudioVAE encoder produced invalid latents".into());
        }
        Ok(output)
    }

    pub(super) fn decode(&self, pool: &ComputePool, latents: &[f32]) -> Result<Vec<f32>, String> {
        self.decode_chunk(pool, latents, &mut DecodeState::default())
    }

    pub(super) fn decode_chunk(
        &self,
        pool: &ComputePool,
        latents: &[f32],
        state: &mut DecodeState,
    ) -> Result<Vec<f32>, String> {
        if latents.is_empty()
            || !latents.len().is_multiple_of(CHANNELS)
            || latents.iter().any(|v| !v.is_finite())
        {
            return Err("VoxCPM2 AudioVAE expects complete finite 64-channel latent frames".into());
        }
        let samples = (latents.len() / CHANNELS)
            .checked_mul(OUTPUT_SAMPLES_PER_FRAME)
            .ok_or("VoxCPM2 AudioVAE PCM length overflow")?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(samples)
            .map_err(|error| format!("VoxCPM2 AudioVAE PCM allocation: {error}"))?;
        for chunk in latents.chunks(DECODER_BATCH) {
            output.extend(self.decoder.apply(pool, chunk, state)?);
        }
        if output.len() != samples || output.iter().any(|value| !value.is_finite()) {
            return Err("VoxCPM2 AudioVAE decoder produced invalid PCM".into());
        }
        Ok(output)
    }
}

fn validate_config(config_json: &str) -> Result<(), String> {
    let config: Value = serde_json::from_str(config_json)
        .map_err(|error| format!("Invalid VoxCPM2 AudioVAE config: {error}"))?;
    let config = config
        .get("audio_vae_config")
        .and_then(Value::as_object)
        .ok_or("Missing VoxCPM2 audio_vae_config")?;
    for (name, expected, defaulted) in [
        ("encoder_dim", json!(ENCODER_DIM), false),
        ("decoder_dim", json!(DECODER_DIM), false),
        ("encoder_rates", json!(ENCODER_RATES), false),
        ("decoder_rates", json!(DECODER_RATES), false),
        ("latent_dim", json!(CHANNELS), false),
        ("sample_rate", json!(16_000), false),
        ("out_sample_rate", json!(48_000), false),
        ("sr_bin_boundaries", json!(SAMPLE_RATE_BINS), false),
        ("depthwise", json!(true), true),
        ("use_noise_block", json!(false), true),
        ("cond_type", json!("scale_bias"), true),
        ("cond_out_layer", json!(false), true),
    ] {
        if config.get(name).or_else(|| defaulted.then_some(&expected)) != Some(&expected) {
            return Err(format!(
                "Unsupported VoxCPM2 audio_vae_config.{name}, expected {expected}"
            ));
        }
    }
    Ok(())
}

fn tensor(source: &dyn TensorSource, name: &str, shape: &[u64]) -> Result<Vec<f32>, String> {
    require_tensor_type(source, name, shape, &[GGMLType::F32])?;
    let values = load_f32_tensor(source, name, shape)?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "VoxCPM2 AudioVAE tensor {name} contains non-finite values"
        ));
    }
    Ok(values)
}

struct Snake {
    alpha: Vec<f32>,
    inverse: Vec<f32>,
}

impl Snake {
    fn load(source: &dyn TensorSource, name: &str, channels: usize) -> Result<Self, String> {
        let alpha = tensor(source, &format!("{name}.alpha"), &[1, channels as u64, 1])?;
        let inverse: Vec<_> = alpha.iter().map(|value| 1.0 / (value + 1e-9)).collect();
        if inverse.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "VoxCPM2 AudioVAE tensor {name}.alpha has a singular Snake coefficient"
            ));
        }
        Ok(Self { alpha, inverse })
    }

    fn apply(&self, pool: &ComputePool, values: &mut [f32]) {
        let channels = self.alpha.len();
        parallel_rows(pool, channels, values, |_, rows| {
            // Internal rows and both parameter vectors already have the same channel width.
            snake1d_inplace(rows, rows.len() / channels, &self.alpha, &self.inverse)
                .expect("AudioVAE Snake geometry");
        });
    }
}

struct Residual {
    pre: Snake,
    depthwise: Conv,
    post: Snake,
    pointwise: Conv,
}

impl Residual {
    fn load(
        source: &dyn TensorSource,
        prefix: &str,
        channels: usize,
        dilation: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            pre: Snake::load(source, &format!("{prefix}.block.0"), channels)?,
            depthwise: Conv::load(
                source,
                &format!("{prefix}.block.1"),
                Geometry::new(channels, channels, 7, 1, dilation, channels),
            )?,
            post: Snake::load(source, &format!("{prefix}.block.2"), channels)?,
            pointwise: Conv::load(
                source,
                &format!("{prefix}.block.3"),
                Geometry::new(channels, channels, 1, 1, 1, 1),
            )?,
        })
    }

    fn apply(
        &self,
        pool: &ComputePool,
        x: &mut [f32],
        context: &mut ConvContext,
    ) -> Result<(), String> {
        let mut y = x.to_vec();
        self.pre.apply(pool, &mut y);
        y = self.depthwise.apply(pool, &y, context)?;
        self.post.apply(pool, &mut y);
        let y = self
            .pointwise
            .apply(pool, &y, &mut ConvContext::default())?;
        vec_add_into(&y, x);
        Ok(())
    }
}

fn residuals(
    source: &dyn TensorSource,
    prefix: &str,
    first: usize,
    channels: usize,
) -> Result<[Residual; 3], String> {
    let load = |index| {
        Residual::load(
            source,
            &format!("{prefix}.block.{}", first + index),
            channels,
            RESIDUAL_DILATIONS[index],
        )
    };
    Ok([load(0)?, load(1)?, load(2)?])
}

struct EncodeStage {
    residuals: [Residual; 3],
    snake: Snake,
    downsample: Conv,
}

#[derive(Default)]
struct EncodeStageState {
    residuals: [ConvContext; 3],
    downsample: ConvContext,
}

#[derive(Default)]
struct EncoderState {
    stem: ConvContext,
    downsample: [EncodeStageState; ENCODER_RATES.len()],
    mean: ConvContext,
}

struct Encoder {
    stem: Conv,
    stages: Vec<EncodeStage>,
    mean: Conv,
}

impl Encoder {
    fn load(source: &dyn TensorSource) -> Result<Self, String> {
        let stem = Conv::load(
            source,
            "audio_vae.encoder.block.0",
            Geometry::new(1, ENCODER_DIM, 7, 1, 1, 1),
        )?;
        let mut stages = Vec::with_capacity(ENCODER_RATES.len());
        for (i, stride) in ENCODER_RATES.into_iter().enumerate() {
            let input = ENCODER_DIM << i;
            let prefix = format!("audio_vae.encoder.block.{}", i + 1);
            stages.push(EncodeStage {
                residuals: residuals(source, &prefix, 0, input)?,
                snake: Snake::load(source, &format!("{prefix}.block.3"), input)?,
                downsample: Conv::load(
                    source,
                    &format!("{prefix}.block.4"),
                    Geometry::new(input, 2 * input, 2 * stride, stride, 1, 1),
                )?,
            });
        }
        let mean = Conv::load(
            source,
            "audio_vae.encoder.fc_mu",
            Geometry::new(ENCODER_DIM << ENCODER_RATES.len(), CHANNELS, 3, 1, 1, 1),
        )?;
        Ok(Self { stem, stages, mean })
    }

    fn apply(
        &self,
        pool: &ComputePool,
        input: &[f32],
        state: &mut EncoderState,
    ) -> Result<Vec<f32>, String> {
        let mut x = self.stem.apply(pool, input, &mut state.stem)?;
        for (stage, state) in self.stages.iter().zip(&mut state.downsample) {
            for (residual, context) in stage.residuals.iter().zip(&mut state.residuals) {
                residual.apply(pool, &mut x, context)?;
            }
            stage.snake.apply(pool, &mut x);
            x = stage.downsample.apply(pool, &x, &mut state.downsample)?;
        }
        self.mean.apply(pool, &x, &mut state.mean)
    }
}

struct RateCondition {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl RateCondition {
    fn load(source: &dyn TensorSource, index: usize, channels: usize) -> Result<Self, String> {
        // `bucketize(48000, [20000, 30000, 40000])` selects the last row.
        let prefix = format!("audio_vae.decoder.sr_cond_model.{index}");
        let bins = SAMPLE_RATE_BINS.len() + 1;
        let dims = [channels as u64, bins as u64];
        let scale = tensor(source, &format!("{prefix}.scale_embed.weight"), &dims)?;
        let bias = tensor(source, &format!("{prefix}.bias_embed.weight"), &dims)?;
        let start = (bins - 1) * channels;
        Ok(Self {
            scale: scale[start..].to_vec(),
            bias: bias[start..].to_vec(),
        })
    }

    fn apply(&self, pool: &ComputePool, input: &mut [f32]) {
        let channels = self.scale.len();
        parallel_rows(pool, channels, input, |_, rows| {
            let mut out = vec![0.; channels];
            for row in rows.chunks_exact_mut(channels) {
                out.copy_from_slice(&self.bias);
                vec_mad_per_channel_f32(&mut out, row, &self.scale);
                row.copy_from_slice(&out);
            }
        });
    }
}

struct DecodeStage {
    condition: RateCondition,
    snake: Snake,
    upsample: Transpose,
    residuals: [Residual; 3],
}

#[derive(Default)]
struct DecodeStageState {
    upsample_tail: Vec<f32>,
    residuals: [ConvContext; 3],
}

#[derive(Default)]
pub(super) struct DecodeState {
    stem: ConvContext,
    upsample: [DecodeStageState; DECODER_RATES.len()],
    final_conv: ConvContext,
}

struct Decoder {
    stem: Conv,
    project: Conv,
    stages: Vec<DecodeStage>,
    final_snake: Snake,
    final_conv: Conv,
}

impl Decoder {
    fn load(source: &dyn TensorSource) -> Result<Self, String> {
        let stem = Conv::load(
            source,
            "audio_vae.decoder.model.0",
            Geometry::new(CHANNELS, CHANNELS, 7, 1, 1, CHANNELS),
        )?;
        let project = Conv::load(
            source,
            "audio_vae.decoder.model.1",
            Geometry::new(CHANNELS, DECODER_DIM, 1, 1, 1, 1),
        )?;
        let mut stages = Vec::with_capacity(DECODER_RATES.len());
        for (stage, stride) in DECODER_RATES.into_iter().enumerate() {
            let index = stage + 2;
            let prefix = format!("audio_vae.decoder.model.{index}");
            let input = DECODER_DIM >> stage;
            let output = input / 2;
            stages.push(DecodeStage {
                condition: RateCondition::load(source, index, input)?,
                snake: Snake::load(source, &format!("{prefix}.block.0"), input)?,
                upsample: Transpose::load(
                    source,
                    &format!("{prefix}.block.1"),
                    input,
                    output,
                    stride,
                )?,
                residuals: residuals(source, &prefix, 2, output)?,
            });
        }
        let channels = DECODER_DIM >> DECODER_RATES.len();
        let post = DECODER_RATES.len() + 2;
        let final_snake =
            Snake::load(source, &format!("audio_vae.decoder.model.{post}"), channels)?;
        let final_conv = Conv::load(
            source,
            &format!("audio_vae.decoder.model.{}", post + 1),
            Geometry::new(channels, 1, 7, 1, 1, 1),
        )?;
        Ok(Self {
            stem,
            project,
            stages,
            final_snake,
            final_conv,
        })
    }

    fn apply(
        &self,
        pool: &ComputePool,
        input: &[f32],
        state: &mut DecodeState,
    ) -> Result<Vec<f32>, String> {
        let mut x = self.stem.apply(pool, input, &mut state.stem)?;
        x = self.project.apply(pool, &x, &mut ConvContext::default())?;
        for (stage, state) in self.stages.iter().zip(&mut state.upsample) {
            stage.condition.apply(pool, &mut x);
            stage.snake.apply(pool, &mut x);
            x = stage.upsample.apply(pool, &x, &mut state.upsample_tail)?;
            for (residual, context) in stage.residuals.iter().zip(&mut state.residuals) {
                residual.apply(pool, &mut x, context)?;
            }
        }
        self.final_snake.apply(pool, &mut x);
        let mut out = self.final_conv.apply(pool, &x, &mut state.final_conv)?;
        parallel_rows(pool, 1, &mut out, |_, rows| {
            for sample in rows {
                *sample = sample.tanh();
            }
        });
        Ok(out)
    }
}
