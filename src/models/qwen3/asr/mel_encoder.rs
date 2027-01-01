use crate::ops::audio::transformer::{
    apply_gelu_erf, apply_gelu_erf_exact, checked_product, full_attention_exact_into, layer_norm,
    layer_norm_rows, reserved_f32, resize_f32, LayerNormWeights,
};
#[cfg(test)]
use crate::ops::audio::transformer::{
    attention_softmax, attention_softmax_exact, transpose_value_head,
};
#[cfg(test)]
use crate::ops::dot_f32_reference_order;
#[cfg(test)]
use crate::ops::gelu_erf;

// Qwen3-Audio model: transformer-based audio encoder.
//
// Phase 4b split from qwen3a.rs. Owns: Qwen3AudioConfig, Qwen3AudioModel, the per-layer
// weight structs, validate_qwen3a_source, and corresponding tests.

use crate::core::tensor::{GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{QuantizedTensor, Weight};
use crate::ops::{bf16_to_f32, dot_f16_f16_bytes, f16_to_f32, quantize_q8_0_into, vec_add_into};
use std::sync::Arc;

use crate::ops::audio::frontend::{
    compute_log_mel, decode_pcm16_wav, log_mel_windows, periodic_hann_window, reflect_pad,
    split_mel_windows, AsrAudioError, MelWindow, CHUNK_FRAMES, MEL_BINS, WINDOW_FRAMES,
};

/// The audio tower's convolution width (`downsample_hidden_size`). Both
/// published members of the family -- the 0.6B checkpoint and the 1.7B one
/// behind `dots.scribe-mini` -- use 480, and the mmproj metadata carries no
/// key for it, so it stays a constant here.
const CONV_WIDTH: usize = 480;

/// The convolution output's width: `CONV_WIDTH` channels times the 16 mel
/// bands the three stride-two convolutions leave behind (128 -> 64 -> 32 ->
/// 16). This is the `conv_out` projection's input width.
const CONV_OUT_LENGTH: usize = CONV_WIDTH * 16;

/// The position table's length (`max_source_positions`). The upstream's
/// table is a computed sinusoid, not a parameter, so the length comes from
/// the checkpoint's config -- and both family members use 1500.
const POSITION_COUNT: usize = 1500;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen3AudioConfig {
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub mel_bins: usize,
    pub projection: usize,
    pub epsilon: f32,
}

impl Qwen3AudioConfig {
    pub fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        validate_qwen3a_source(source)
    }
}

struct F16Tensor {
    bytes: &'static [u8],
    dims: Vec<u64>,
}

pub(in crate::models::qwen3) struct AudioLinear {
    pub(in crate::models::qwen3) weight: Weight<'static>,
    pub(in crate::models::qwen3) input: usize,
    pub(in crate::models::qwen3) output: usize,
    pub(in crate::models::qwen3) bias: Vec<f32>,
}

struct Conv2dWeights {
    weight: F16Tensor,
    bias: Vec<f32>,
    input_channels: usize,
    output_channels: usize,
}

struct AudioHidden {
    values: Vec<f32>,
    tokens: usize,
}

impl AudioHidden {
    /// Drop the padded positions, the way the upstream does.
    ///
    /// The upstream keeps only the **valid** post-convolution positions of
    /// every chunk: the ones whose input frames were real (`valid_mask` in
    /// `Qwen3ASREncoder.forward`).  The padded ones are *removed from the
    /// sequence* before the Transformer runs, so the attention never sees
    /// them and the valid rows do not depend on them.
    ///
    /// The tower used to keep them: every position of every chunk went into
    /// the attention, so a valid row was pulled around by the padded
    /// positions after it.  The deviation grew with the row index, which is
    /// exactly what that predicts (COMPLETED_NOTES §2.8).
    ///
    /// `counts` says how many of each chunk's thirteen positions are real.
    fn select_valid_positions(&mut self, counts: &[usize]) -> Result<(), String> {
        if self.tokens == 0 || counts.is_empty() || self.tokens != counts.len() * 13 {
            return Err("Invalid audio position selection".into());
        }
        let width = self.values.len() / self.tokens;
        let kept: usize = counts.iter().sum();
        if kept > self.tokens {
            return Err("Invalid audio position selection".into());
        }
        let mut values = Vec::with_capacity(kept * width);
        for (chunk, count) in counts.iter().enumerate() {
            let start = chunk * 13 * width;
            let end = start + count * width;
            values.extend_from_slice(&self.values[start..end]);
        }
        self.values = values;
        self.tokens = kept;
        Ok(())
    }
}

/// The upstream's `_post_cnn_length`: the length after three convolutions
/// of kernel 3, stride 2 and padding 1.
///
/// A chunk of `n` Mel frames becomes `ceil(n / 2)` positions per
/// convolution, which is `(n - 1) / 2 + 1` for `n > 0`; an empty chunk
/// stays empty.
fn post_cnn_length(length: usize) -> usize {
    let mut length = length;
    for _ in 0..3 {
        length = if length > 0 { (length - 1) / 2 + 1 } else { 0 };
    }
    length
}

/// How many of each chunk's post-convolution positions are real.
///
/// One entry per chunk of a hundred Mel frames.  A chunk's real frames are
/// the window's valid frames that fall inside it.
fn valid_chunk_positions(window: &MelWindow) -> Result<Vec<usize>, String> {
    if window.frames == 0 || window.frames % CHUNK_FRAMES != 0 {
        return Err("Invalid Mel window frame count".into());
    }
    let chunks = window.frames / CHUNK_FRAMES;
    let mut counts = Vec::with_capacity(chunks);
    for chunk in 0..chunks {
        let start = chunk * CHUNK_FRAMES;
        let valid = window.valid_frames.saturating_sub(start).min(CHUNK_FRAMES);
        counts.push(post_cnn_length(valid));
    }
    Ok(counts)
}

pub(crate) struct AudioEmbeddings {
    pub values: Vec<f32>,
    pub tokens: usize,
    pub dim: usize,
}

impl AudioEmbeddings {
    /// Keep the first `tokens` rows.
    ///
    /// The upstream keeps only the *valid* post-convolution positions of the
    /// last chunk (its `_post_cnn_length`), while the tower here keeps
    /// every position of every chunk.  The positions the upstream keeps are
    /// the tower's first ones -- the padded input and the convolution are
    /// the same -- so the surplus sits at the end.
    pub(crate) fn truncated(&self, tokens: usize) -> Result<Self, String> {
        if tokens > self.tokens {
            return Err(format!(
                "cannot keep {tokens} of the {} audio rows",
                self.tokens
            ));
        }
        let values = checked_product("audio rows", tokens, self.dim)?;
        if values > self.values.len() {
            return Err("audio rows overflow the embeddings".to_string());
        }
        Ok(Self {
            values: self.values[..values].to_vec(),
            tokens,
            dim: self.dim,
        })
    }
}

pub(in crate::models::qwen3) struct AudioTransformerLayer {
    pub(in crate::models::qwen3) ln1: LayerNormWeights,
    pub(in crate::models::qwen3) q: AudioLinear,
    pub(in crate::models::qwen3) k: AudioLinear,
    pub(in crate::models::qwen3) v: AudioLinear,
    pub(in crate::models::qwen3) output: AudioLinear,
    pub(in crate::models::qwen3) ln2: LayerNormWeights,
    pub(in crate::models::qwen3) up: AudioLinear,
    pub(in crate::models::qwen3) down: AudioLinear,
}

struct AudioScratch {
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attention: Vec<f32>,
    attention_output: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
    projected: Vec<f32>,
    q8: Vec<u8>,
    scales: Vec<f32>,
    scores: Vec<f32>,
}

pub struct Qwen3AudioModel {
    source: Arc<dyn TensorSource>,
    config: Qwen3AudioConfig,
    pool: Arc<ComputePool>,
    conv: [Conv2dWeights; 3],
    conv_out: AudioLinear,
    positions: Vec<f32>,
    layers: Vec<AudioTransformerLayer>,
    post_ln: LayerNormWeights,
    projector_1: AudioLinear,
    projector_2: AudioLinear,
    /// The Transformer's device session, when the policy asked for one.
    ///
    /// The convolution stack stays on the host, so the session owns the
    /// Transformer and the projector only.
    #[cfg(feature = "vulkan")]
    device: std::sync::Mutex<Option<super::device::AudioDevice>>,
    #[cfg(test)]
    encoded_window_tokens: std::sync::Mutex<Vec<usize>>,
}

impl Qwen3AudioModel {
    pub fn from_source(
        source: Arc<dyn TensorSource>,
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let config = Qwen3AudioConfig::from_source(source.as_ref())?;
        let conv = [
            load_conv2d(&source, "a.conv2d.1", 1, 480)?,
            load_conv2d(&source, "a.conv2d.2", 480, 480)?,
            load_conv2d(&source, "a.conv2d.3", 480, 480)?,
        ];
        let conv_out = AudioLinear::load(
            &source,
            "a.conv_out.weight",
            None,
            CONV_OUT_LENGTH,
            config.hidden,
            GGMLType::F16,
            config.layers,
        )?;
        let positions = load_f32_tensor(
            source.as_ref(),
            "a.position_embd.weight",
            &[
                to_u64(config.hidden, "audio hidden width")?,
                to_u64(POSITION_COUNT, "audio position count")?,
            ],
        )?;
        let hidden_dim = [to_u64(config.hidden, "audio hidden width")?];
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(config.layers)
            .map_err(|_| "Failed to allocate audio Transformer layers".to_string())?;
        for layer in 0..config.layers {
            let prefix = format!("a.blk.{layer}");
            layers.push(AudioTransformerLayer {
                ln1: LayerNormWeights::load(
                    source.as_ref(),
                    &format!("{prefix}.ln1"),
                    &hidden_dim,
                )?,
                q: AudioLinear::load(
                    &source,
                    &format!("{prefix}.attn_q.weight"),
                    Some(&format!("{prefix}.attn_q.bias")),
                    config.hidden,
                    config.hidden,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
                k: AudioLinear::load(
                    &source,
                    &format!("{prefix}.attn_k.weight"),
                    Some(&format!("{prefix}.attn_k.bias")),
                    config.hidden,
                    config.hidden,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
                v: AudioLinear::load(
                    &source,
                    &format!("{prefix}.attn_v.weight"),
                    Some(&format!("{prefix}.attn_v.bias")),
                    config.hidden,
                    config.hidden,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
                output: AudioLinear::load(
                    &source,
                    &format!("{prefix}.attn_out.weight"),
                    Some(&format!("{prefix}.attn_out.bias")),
                    config.hidden,
                    config.hidden,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
                ln2: LayerNormWeights::load(
                    source.as_ref(),
                    &format!("{prefix}.ln2"),
                    &hidden_dim,
                )?,
                up: AudioLinear::load(
                    &source,
                    &format!("{prefix}.ffn_up.weight"),
                    Some(&format!("{prefix}.ffn_up.bias")),
                    config.hidden,
                    config.ffn,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
                down: AudioLinear::load(
                    &source,
                    &format!("{prefix}.ffn_down.weight"),
                    Some(&format!("{prefix}.ffn_down.bias")),
                    config.ffn,
                    config.hidden,
                    GGMLType::Q8_0,
                    config.layers,
                )?,
            });
        }
        let post_ln = LayerNormWeights::load(source.as_ref(), "a.post_ln", &hidden_dim)?;
        let projector_1 = AudioLinear::load(
            &source,
            "mm.a.mlp.1.weight",
            Some("mm.a.mlp.1.bias"),
            config.hidden,
            config.hidden,
            GGMLType::Q8_0,
            config.layers,
        )?;
        let projector_2 = AudioLinear::load(
            &source,
            "mm.a.mlp.2.weight",
            Some("mm.a.mlp.2.bias"),
            config.hidden,
            config.projection,
            GGMLType::Q8_0,
            config.layers,
        )?;
        Ok(Self {
            source,
            config,
            pool,
            conv,
            conv_out,
            positions,
            layers,
            post_ln,
            projector_1,
            projector_2,
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(None),
            #[cfg(test)]
            encoded_window_tokens: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Put the Transformer's device session in place, when the policy asks
    /// for one.
    ///
    /// The audio tower is a **partial** device path: the convolution stack
    /// stays on the host whatever the policy says.  So a device that cannot
    /// host the Transformer is a note, not an error -- the tower runs on the
    /// host and says so.
    #[cfg(feature = "vulkan")]
    pub(crate) fn enable_device(&self) {
        self.enable_device_with(crate::compute::ComputePolicy::legacy());
    }

    /// The same, with the policy spelled out.
    #[cfg(feature = "vulkan")]
    pub(crate) fn enable_device_with(&self, policy: crate::compute::ComputePolicy) {
        if policy == crate::compute::ComputePolicy::Cpu {
            return;
        }
        let context = match policy.context() {
            Ok(Some(context)) => context,
            Ok(None) => return,
            Err(error) => {
                eprintln!("[GPU] Qwen3-ASR audio tower unavailable: {error}");
                return;
            }
        };
        // The widest window the tower sees: eight chunks of a hundred
        // frames, thirteen tokens each.
        let max_tokens = (WINDOW_FRAMES / CHUNK_FRAMES) * 13;
        match super::device::AudioDevice::new(
            context,
            self.config.hidden,
            self.config.ffn,
            self.config.heads,
            self.config.projection,
            self.config.epsilon,
            max_tokens,
            &self.layers,
            &self.post_ln,
            &self.projector_1,
            &self.projector_2,
            // The exact LayerNorm needs `shaderFloat64`.
            context.supports_shader_float64(),
        ) {
            Ok(device) => {
                if let Ok(mut guard) = self.device.lock() {
                    *guard = Some(device);
                }
                eprintln!("[GPU] Qwen3-ASR audio tower: the Transformer runs on the device");
            }
            Err(error) => {
                eprintln!(
                    "[GPU] Qwen3-ASR audio tower unavailable: {error}. \
                     The tower runs on the host."
                );
            }
        }
    }

    pub(crate) fn encode(&self, windows: &[MelWindow]) -> Result<AudioEmbeddings, String> {
        if windows.is_empty() {
            return Err("Audio encoder requires at least one Mel window".into());
        }
        let total_tokens = windows.iter().try_fold(0usize, |total, window| {
            let tokens = window_token_count(window)?;
            total
                .checked_add(tokens)
                .ok_or_else(|| "Audio token count overflow".to_string())
        })?;
        let output_len = checked_product(
            "audio embedding values",
            total_tokens,
            self.config.projection,
        )?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(output_len)
            .map_err(|_| "Failed to allocate audio embedding values".to_string())?;
        for window in windows {
            let embeddings = self.encode_window(window)?;
            if embeddings.dim != self.config.projection
                || embeddings.tokens == 0
                || embeddings.values.len()
                    != checked_product(
                        "window audio embedding values",
                        embeddings.tokens,
                        embeddings.dim,
                    )?
                || embeddings.values.iter().any(|value| !value.is_finite())
            {
                return Err("Invalid projected audio window".into());
            }
            values.extend_from_slice(&embeddings.values);
        }
        if values.len() != output_len || values.iter().any(|value| !value.is_finite()) {
            return Err("Invalid audio embedding output".into());
        }
        Ok(AudioEmbeddings {
            values,
            tokens: total_tokens,
            dim: self.config.projection,
        })
    }

    pub fn config(&self) -> Qwen3AudioConfig {
        self.config
    }

    fn encode_window(&self, window: &MelWindow) -> Result<AudioEmbeddings, String> {
        let tw0 = std::time::Instant::now();
        let mut hidden = self.encode_convolution(window)?;
        let tw1 = std::time::Instant::now();
        if hidden.tokens == 0 || self.layers.len() != self.config.layers {
            return Err("Invalid audio Transformer configuration".into());
        }
        #[cfg(test)]
        self.encoded_window_tokens
            .lock()
            .map_err(|_| "Audio test counter poisoned".to_string())?
            .push(hidden.tokens);
        add_position_embeddings(&mut hidden, &self.positions, self.config.hidden)?;
        // The upstream drops the padded positions of every chunk from the
        // sequence before the Transformer runs, so the attention never sees
        // them.  The tower used to keep them, which made the valid rows
        // depend on the padded ones (COMPLETED_NOTES §2.8).
        hidden.select_valid_positions(&valid_chunk_positions(window)?)?;
        #[cfg(feature = "vulkan")]
        if let Some(values) = self.encode_window_on_device(&hidden)? {
            eprintln!(
                "    [enc-window] tokens={} conv={:.3}s device={:.3}s",
                hidden.tokens,
                (tw1 - tw0).as_secs_f64(),
                (std::time::Instant::now() - tw1).as_secs_f64(),
            );
            return Ok(AudioEmbeddings {
                values,
                tokens: hidden.tokens,
                dim: self.config.projection,
            });
        }
        let head_dim = self
            .config
            .hidden
            .checked_div(self.config.heads)
            .filter(|head_dim| *head_dim > 0 && *head_dim * self.config.heads == self.config.hidden)
            .ok_or_else(|| "Invalid audio attention head shape".to_string())?;
        let mut scratch = AudioScratch::new(
            hidden.tokens,
            self.config.hidden,
            self.config.ffn,
            self.config.projection,
        )?;

        for layer in &self.layers {
            let tl0 = std::time::Instant::now();
            layer_norm_rows(
                &hidden.values,
                hidden.tokens,
                &layer.ln1,
                self.config.epsilon,
                &mut scratch.normed,
            )?;
            layer.q.project(
                &scratch.normed,
                hidden.tokens,
                &self.pool,
                &mut scratch.q,
                &mut scratch.q8,
                &mut scratch.scales,
            )?;
            layer.k.project(
                &scratch.normed,
                hidden.tokens,
                &self.pool,
                &mut scratch.k,
                &mut scratch.q8,
                &mut scratch.scales,
            )?;
            layer.v.project(
                &scratch.normed,
                hidden.tokens,
                &self.pool,
                &mut scratch.v,
                &mut scratch.q8,
                &mut scratch.scales,
            )?;
            full_attention_exact_into(
                &scratch.q,
                &scratch.k,
                &scratch.v,
                hidden.tokens,
                self.config.heads,
                head_dim,
                &mut scratch.scores,
                &mut scratch.attention,
            )?;
            layer.output.project(
                &scratch.attention,
                hidden.tokens,
                &self.pool,
                &mut scratch.attention_output,
                &mut scratch.q8,
                &mut scratch.scales,
            )?;
            add_residual(&mut hidden.values, &scratch.attention_output)?;
            layer_norm_rows(
                &hidden.values,
                hidden.tokens,
                &layer.ln2,
                self.config.epsilon,
                &mut scratch.normed,
            )?;
            let normed = std::mem::take(&mut scratch.normed);
            audio_ffn(
                &normed,
                hidden.tokens,
                &layer.up,
                &layer.down,
                &self.pool,
                &mut scratch,
            )?;
            scratch.normed = normed;
            add_residual(&mut hidden.values, &scratch.ffn_down)?;
            let _ = tl0;
        }
        let tw2 = std::time::Instant::now();

        audio_projector(
            &hidden.values,
            hidden.tokens,
            &self.post_ln,
            &self.projector_1,
            &self.projector_2,
            self.config.epsilon,
            &self.pool,
            &mut scratch,
        )?;
        let tw3 = std::time::Instant::now();
        eprintln!(
            "    [enc-window] tokens={} conv={:.3}s layers={:.3}s ({:.3}s/layer) projector={:.3}s",
            hidden.tokens,
            (tw1 - tw0).as_secs_f64(),
            (tw2 - tw1).as_secs_f64(),
            (tw2 - tw1).as_secs_f64() / self.layers.len() as f64,
            (tw3 - tw2).as_secs_f64(),
        );

        #[cfg(feature = "parity-trace")]
        {
            // The checkpoint is the transformer's output, **before** the
            // projector's `post_ln`.  `scratch.normed` is the wrong source
            // here: `audio_projector` overwrites it with the post-LN
            // values, so reporting it would compare the projector's
            // *input* against a reference that stops at the transformer
            // (`tools/oracle/search_asr/audio_oracle.py`).
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "asr.after_transformer",
                None,
                &[hidden.tokens, self.config.hidden],
                &hidden.values,
            ));
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "asr.projected",
                None,
                &[hidden.tokens, self.config.projection],
                &scratch.projected,
            ));
        }
        Ok(AudioEmbeddings {
            values: std::mem::take(&mut scratch.projected),
            tokens: hidden.tokens,
            dim: self.config.projection,
        })
    }

    /// Run the Transformer and the projector on the device.
    ///
    /// `Ok(None)` means the tower has no device session, so the caller runs
    /// the host path.  A device that fails mid-run is a fallback, not an
    /// error: the tower is a partial device path, and the host's answer is
    /// the same one.
    #[cfg(feature = "vulkan")]
    fn encode_window_on_device(&self, hidden: &AudioHidden) -> Result<Option<Vec<f32>>, String> {
        let mut guard = self
            .device
            .lock()
            .map_err(|_| "Audio device lock poisoned".to_string())?;
        let Some(device) = guard.as_mut() else {
            return Ok(None);
        };
        match device.encode(&hidden.values, hidden.tokens) {
            Ok(values) => Ok(Some(values)),
            Err(error) => {
                eprintln!("[GPU] Qwen3-ASR audio tower: {error}. The tower runs on the host.");
                *guard = None;
                Ok(None)
            }
        }
    }

    fn encode_convolution(&self, window: &MelWindow) -> Result<AudioHidden, String> {
        if window.frames == 0
            || window.frames > WINDOW_FRAMES
            || window.frames % CHUNK_FRAMES != 0
            || window.valid_frames == 0
            || window.valid_frames > window.frames
        {
            return Err("Invalid Mel window frame count".into());
        }
        let expected = checked_product("Mel window values", MEL_BINS, window.frames)?;
        if window.values.len() != expected || window.values.iter().any(|value| !value.is_finite()) {
            return Err("Invalid Mel window values".into());
        }

        let chunks = window.frames / CHUNK_FRAMES;
        let tokens = checked_product("convolution tokens", chunks, 13)?;
        let hidden_len = checked_product("convolution hidden values", tokens, self.config.hidden)?;
        let mut hidden = Vec::new();
        hidden
            .try_reserve_exact(hidden_len)
            .map_err(|_| "Failed to allocate convolution hidden values".to_string())?;
        let conv0 = &self.conv[0];
        let conv1 = &self.conv[1];
        let conv2 = &self.conv[2];
        let window_values = &window.values;

        // Per-chunk closure: runs 3 conv2d layers + flatten. Each chunk gets
        // its own scratch buffers; chunks are fully independent, so the pool
        // can dispatch them across workers. The projection is done once over
        // all chunks after they are reassembled in order.
        let process_chunk = |chunk_index: usize| -> Result<(Vec<f32>, Option<f64>), String> {
            let mut chunk = reserved_f32(
                "Mel convolution chunk",
                checked_product("Mel convolution chunk", MEL_BINS, CHUNK_FRAMES)?,
            )?;
            let mut stage_a = Vec::new();
            let mut stage_b = Vec::new();

            let tcc0 = std::time::Instant::now();
            for mel in 0..MEL_BINS {
                let source_start = checked_product("Mel chunk source", mel, window.frames)?
                    .checked_add(checked_product(
                        "Mel chunk offset",
                        chunk_index,
                        CHUNK_FRAMES,
                    )?)
                    .ok_or_else(|| "Mel chunk source range overflow".to_string())?;
                let source_end = source_start
                    .checked_add(CHUNK_FRAMES)
                    .ok_or_else(|| "Mel chunk source range overflow".to_string())?;
                let destination_start =
                    checked_product("Mel chunk destination", mel, CHUNK_FRAMES)?;
                chunk[destination_start..destination_start + CHUNK_FRAMES]
                    .copy_from_slice(&window_values[source_start..source_end]);
            }

            let (height, width) =
                conv2d_stride2_padding1(&chunk, 1, MEL_BINS, CHUNK_FRAMES, conv0, &mut stage_a)?;
            apply_gelu(&mut stage_a)?;
            let (height, width) =
                conv2d_stride2_padding1(&stage_a, 480, height, width, conv1, &mut stage_b)?;
            apply_gelu(&mut stage_b)?;
            let (height, width) =
                conv2d_stride2_padding1(&stage_b, 480, height, width, conv2, &mut stage_a)?;
            apply_gelu(&mut stage_a)?;
            let conv_seconds = if chunk_index == 0 {
                Some(tcc0.elapsed().as_secs_f64())
            } else {
                None
            };
            if (height, width) != (16, 13) {
                return Err(format!(
                    "Invalid final convolution shape: [1,480,{height},{width}]"
                ));
            }

            #[cfg(feature = "parity-trace")]
            crate::parity_trace::report(crate::parity_trace::checkpoint(
                "asr.after_conv_blocks",
                None,
                &[1, 480, height, width],
                &stage_a,
            ));

            let mut flattened = Vec::new();
            flatten_conv_output(&stage_a, 480, height, width, &mut flattened)?;
            Ok((flattened, conv_seconds))
        };

        let per_chunk = run_chunks_in_pool(&self.pool, chunks, process_chunk)?;

        let mut flattened = Vec::with_capacity(chunks * 13 * 480);
        let mut conv_seconds = None;
        for (chunk, timing) in per_chunk {
            if conv_seconds.is_none() {
                conv_seconds = timing;
            }
            flattened.extend_from_slice(&chunk);
        }

        let tproj = std::time::Instant::now();
        self.conv_out
            .project_f16_with_pool(&flattened, tokens, &mut hidden, false, &self.pool)?;
        if let Some(conv_s) = conv_seconds {
            eprintln!(
                "    [enc-conv] 3xconv2d={:.3}s project_f16={:.3}s",
                conv_s,
                tproj.elapsed().as_secs_f64()
            );
        }
        if hidden.len() != hidden_len || hidden.iter().any(|value| !value.is_finite()) {
            return Err("Invalid convolution hidden output".into());
        }
        Ok(AudioHidden {
            values: hidden,
            tokens,
        })
    }
}

impl AudioScratch {
    fn new(tokens: usize, hidden: usize, ffn: usize, projection: usize) -> Result<Self, String> {
        if tokens == 0 || hidden == 0 || ffn == 0 || projection == 0 {
            return Err("Audio scratch dimensions must be non-zero".into());
        }
        let hidden_values = checked_product("audio scratch hidden values", tokens, hidden)?;
        let ffn_values = checked_product("audio scratch FFN values", tokens, ffn)?;
        let projected_values =
            checked_product("audio scratch projected values", tokens, projection)?;
        let max_input = hidden.max(ffn);
        if max_input % 32 != 0 {
            return Err("Q8_0 audio width must be divisible by 32".into());
        }
        Ok(Self {
            normed: reserved_f32("audio normalized values", hidden_values)?,
            q: reserved_f32("audio queries", hidden_values)?,
            k: reserved_f32("audio keys", hidden_values)?,
            v: reserved_f32("audio values", hidden_values)?,
            attention: reserved_f32("audio attention values", hidden_values)?,
            attention_output: reserved_f32("audio attention output", hidden_values)?,
            ffn_up: reserved_f32("audio FFN up values", ffn_values)?,
            ffn_down: reserved_f32("audio FFN down values", hidden_values)?,
            projected: reserved_f32("projected audio values", projected_values)?,
            q8: reserved_u8("audio quantized values", max_input)?,
            scales: reserved_f32("audio quantization scales", max_input / 32)?,
            scores: reserved_f32("audio attention scores", tokens)?,
        })
    }
}

impl AudioLinear {
    pub(in crate::models::qwen3) fn load(
        source: &Arc<dyn TensorSource>,
        weight_name: &str,
        bias_name: Option<&str>,
        input: usize,
        output: usize,
        kind: GGMLType,
        audio_layers: usize,
    ) -> Result<Self, String> {
        // Trust the tensor's actual ggml_type when present — some
        // Unsloth re-quantization rounds trip Q8_0 → BF16 (or F16 ↔ BF16)
        // and we want to accept any of them. Only fall back to the
        // caller's hint when the tensor is missing (which becomes a
        // "Missing tensor" error from `static_tensor` anyway).
        let kind = source
            .tensor_info(weight_name)
            .map(|info| info.ggml_type)
            .unwrap_or(kind);
        let allowed = (weight_name == "a.conv_out.weight"
            && matches!(kind, GGMLType::F16 | GGMLType::BF16))
            || (matches!(kind, GGMLType::F16 | GGMLType::BF16)
                && is_qwen25_omni_audio_linear(weight_name))
            || (matches!(kind, GGMLType::Q8_0 | GGMLType::BF16)
                && is_q8_audio_linear(weight_name, audio_layers));
        if !allowed {
            return Err(format!(
                "Unsupported audio linear tensor {weight_name} type {kind:?}"
            ));
        }
        let dims = [
            to_u64(input, "audio linear input")?,
            to_u64(output, "audio linear output")?,
        ];
        let weight_bytes = static_tensor(source, weight_name, &dims, kind)?;
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            weight_bytes,
            kind,
            input,
            output,
        ));
        let bias = match bias_name {
            Some(name) => load_f32_tensor(source.as_ref(), name, &[dims[1]])?,
            None => Vec::new(),
        };
        Ok(Self {
            weight,
            input,
            output,
            bias,
        })
    }

    /// Per-row body of [`Self::project_f16_with_pool`]. Rows are independent:
    /// the caller guarantees disjoint `output_row` slices.
    fn project_f16_row(&self, input_row: &[f32], output_row: &mut [f32], round_activations: bool) {
        if !input_row.iter().all(|value| *value == 0.0) {
            if round_activations {
                self.weight.kernel.forward_prepared(
                    input_row,
                    &[],
                    &[],
                    None,
                    output_row,
                    self.input,
                    self.output,
                    0,
                    1,
                );
            } else {
                self.weight
                    .kernel
                    .forward(input_row, output_row, self.input, self.output);
            }
        }
        if !self.bias.is_empty() {
            for (value, bias) in output_row.iter_mut().zip(&self.bias) {
                *value += *bias;
            }
        }
    }

    fn validate_f16_projection(&self, input: &[f32], rows: usize) -> Result<(), String> {
        // Accept F16 or BF16 — the matmul contract is identical and the
        // F16/BF16 kernel dispatch handles both.
        if !matches!(self.weight.ggml_type, GGMLType::F16 | GGMLType::BF16)
            || (!self.bias.is_empty() && self.bias.len() != self.output)
        {
            return Err("Invalid F16 audio projection".into());
        }
        let input_len = checked_product("audio projection input", rows, self.input)?;
        if input.len() != input_len || input.iter().any(|value| !value.is_finite()) {
            return Err("Invalid audio projection input".into());
        }
        Ok(())
    }

    /// Project F32 activations through an F16 (or BF16) weight matrix.
    ///
    /// When `round_activations` is `true`, the F32 input is rounded to
    /// F16 before the matmul (the ggml F16×F16 activation-quantization
    /// contract used by Qwen2.5-Omni's audio path). When `false`, the
    /// F32 input is consumed directly via the F16×F32 SIMD path (used
    /// by Qwen3-ASR's audio path). The two paths give the same result
    /// bit-for-bit when activations are exact in F16; they may differ
    /// at the LSB for values near F16 quantization boundaries.
    ///
    /// Rows are split by `(ith, nth)` on `pool`; the pool joins every worker
    /// before returning, so the disjoint row slices are the only aliasing the
    /// raw pointers rely on.
    pub(in crate::models::qwen3) fn project_f16_with_pool(
        &self,
        input: &[f32],
        rows: usize,
        result: &mut Vec<f32>,
        round_activations: bool,
        pool: &ComputePool,
    ) -> Result<(), String> {
        self.validate_f16_projection(input, rows)?;
        let output_len = checked_product("audio projection output", rows, self.output)?;
        resize_f32(result, "audio projection output", output_len)?;
        result.fill(0.0);
        let input_ptr = input.as_ptr();
        let output_ptr = result.as_mut_ptr();
        let (n_in, n_out) = (self.input, self.output);
        pool.compute(|ith, nth| {
            let per = rows.div_ceil(nth);
            let start = ith * per;
            let end = (start + per).min(rows);
            for row in start..end {
                // SAFETY: the row ranges are disjoint across pool threads and
                // `compute` joins them all before returning.
                let input_row =
                    unsafe { std::slice::from_raw_parts(input_ptr.add(row * n_in), n_in) };
                let output_row =
                    unsafe { std::slice::from_raw_parts_mut(output_ptr.add(row * n_out), n_out) };
                self.project_f16_row(input_row, output_row, round_activations);
            }
        });
        if result.iter().any(|value| !value.is_finite()) {
            return Err("Non-finite F16 audio projection output".to_string());
        }
        Ok(())
    }

    fn project(
        &self,
        input: &[f32],
        rows: usize,
        _pool: &ComputePool,
        result: &mut Vec<f32>,
        q8: &mut [u8],
        scales: &mut [f32],
    ) -> Result<(), String> {
        match self.weight.ggml_type {
            GGMLType::F16 | GGMLType::BF16 => {
                return self.project_dense(input, rows, result);
            }
            GGMLType::Q8_0 => {}
            _ => {
                return Err(format!(
                    "Unsupported audio projection type {:?}",
                    self.weight.ggml_type
                ))
            }
        }
        if self.weight.ggml_type != GGMLType::Q8_0
            || rows == 0
            || self.input == 0
            || self.input % 32 != 0
            || self.output == 0
            || self.bias.len() != self.output
            || self.bias.iter().any(|value| !value.is_finite())
        {
            return Err("Invalid Q8_0 audio projection".into());
        }
        let input_len = checked_product("Q8_0 audio projection input", rows, self.input)?;
        let output_len = checked_product("Q8_0 audio projection output", rows, self.output)?;
        if input.len() != input_len
            || input.iter().any(|value| !value.is_finite())
            || q8.len() < self.input
            || scales.len() < self.input / 32
        {
            return Err("Invalid Q8_0 audio projection tensors".into());
        }
        resize_f32(result, "Q8_0 audio projection output", output_len)?;
        result.fill(0.0);

        let n_in = self.input;
        let n_out = self.output;

        for row in 0..rows {
            let input_row = &input[row * n_in..(row + 1) * n_in];
            let output_row = &mut result[row * n_out..(row + 1) * n_out];

            quantize_q8_0_into(input_row, n_in, &mut q8[..n_in], &mut scales[..n_in / 32]);

            self.weight.kernel.forward_prepared(
                input_row,
                &q8[..n_in],
                &scales[..n_in / 32],
                None,
                output_row,
                n_in,
                n_out,
                0,
                1,
            );

            for (value, bias) in output_row.iter_mut().zip(&self.bias) {
                *value += *bias;
                if !value.is_finite() {
                    return Err("Non-finite Q8_0 audio projection output".into());
                }
            }
        }
        Ok(())
    }

    fn project_dense(
        &self,
        input: &[f32],
        rows: usize,
        result: &mut Vec<f32>,
    ) -> Result<(), String> {
        if !matches!(self.weight.ggml_type, GGMLType::F16 | GGMLType::BF16)
            || rows == 0
            || self.input == 0
            || self.output == 0
            || (!self.bias.is_empty() && self.bias.len() != self.output)
            || self.bias.iter().any(|value| !value.is_finite())
        {
            return Err("Invalid dense audio projection".into());
        }
        let input_len = checked_product("dense audio projection input", rows, self.input)?;
        if input.len() != input_len || input.iter().any(|value| !value.is_finite()) {
            return Err("Invalid dense audio projection input".into());
        }
        let output_len = checked_product("dense audio projection output", rows, self.output)?;
        resize_f32(result, "dense audio projection output", output_len)?;
        for (input_row, output_row) in input
            .chunks_exact(self.input)
            .zip(result.chunks_exact_mut(self.output))
        {
            self.weight
                .kernel
                .forward(input_row, output_row, self.input, self.output);
            for (value, bias) in output_row.iter_mut().zip(&self.bias) {
                *value += *bias;
            }
        }
        if result.iter().any(|value| !value.is_finite()) {
            return Err("Non-finite dense audio projection output".into());
        }
        Ok(())
    }
}

#[cfg(target_arch = "aarch64")]
fn ggml_q8_chunk_shape(output: usize, rows: usize, threads: usize) -> (usize, usize) {
    let chunk_size = if output == 1 || rows == 1 { 64 } else { 16 };
    let mut output_chunks = output.div_ceil(chunk_size);
    let mut input_chunks = rows.div_ceil(chunk_size);
    if output_chunks * input_chunks < threads * 4 {
        (output_chunks, input_chunks) = if output > rows {
            (threads, 1)
        } else {
            (1, threads)
        };
    }
    (output.div_ceil(output_chunks), rows.div_ceil(input_chunks))
}

fn q8_worker_output_partition(
    output_width: usize,
    thread: usize,
    threads: usize,
) -> Option<std::ops::Range<usize>> {
    if output_width == 0 || threads == 0 || thread >= threads {
        return None;
    }
    let width_per_thread = output_width / threads + usize::from(output_width % threads != 0);
    let start = thread.checked_mul(width_per_thread)?;
    if start >= output_width {
        return None;
    }
    let end = start.saturating_add(width_per_thread).min(output_width);
    Some(start..end)
}

fn is_q8_audio_linear(name: &str, layers: usize) -> bool {
    if matches!(name, "mm.a.mlp.1.weight" | "mm.a.mlp.2.weight") {
        return true;
    }
    let Some((layer, suffix)) = name
        .strip_prefix("a.blk.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    layer.parse::<usize>().is_ok_and(|layer| layer < layers)
        && matches!(
            suffix,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_out.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
        )
}

fn is_qwen25_omni_audio_linear(name: &str) -> bool {
    if name == "mm.a.fc.weight" {
        return true;
    }
    let Some((layer, suffix)) = name
        .strip_prefix("a.blk.")
        .and_then(|name| name.split_once('.'))
    else {
        return false;
    };
    layer.parse::<usize>().is_ok_and(|layer| layer < 32)
        && matches!(
            suffix,
            "attn_q.weight"
                | "attn_k.weight"
                | "attn_v.weight"
                | "attn_out.weight"
                | "ffn_up.weight"
                | "ffn_down.weight"
        )
}

fn load_conv2d(
    source: &Arc<dyn TensorSource>,
    prefix: &str,
    input_channels: usize,
    output_channels: usize,
) -> Result<Conv2dWeights, String> {
    let dims = vec![
        3,
        3,
        to_u64(input_channels, "convolution input channels")?,
        to_u64(output_channels, "convolution output channels")?,
    ];
    let weight = F16Tensor {
        bytes: static_tensor(source, &format!("{prefix}.weight"), &dims, GGMLType::F16)?,
        dims,
    };
    let bias = load_f32_tensor(
        source.as_ref(),
        &format!("{prefix}.bias"),
        &[1, 1, to_u64(output_channels, "convolution bias channels")?],
    )?;
    Ok(Conv2dWeights {
        weight,
        bias,
        input_channels,
        output_channels,
    })
}

fn conv2d_stride2_padding1(
    input: &[f32],
    input_channels: usize,
    input_height: usize,
    input_width: usize,
    weights: &Conv2dWeights,
    output: &mut Vec<f32>,
) -> Result<(usize, usize), String> {
    if input_channels == 0 || input_height == 0 || input_width == 0 {
        return Err("Convolution input dimensions must be non-zero".into());
    }
    let input_len = checked_product(
        "convolution input",
        checked_product("convolution input plane", input_channels, input_height)?,
        input_width,
    )?;
    let expected_dims = [
        3,
        3,
        to_u64(input_channels, "convolution input channels")?,
        to_u64(weights.output_channels, "convolution output channels")?,
    ];
    let weight_elements = checked_product(
        "convolution weights",
        checked_product("convolution kernel channels", 9, input_channels)?,
        weights.output_channels,
    )?;
    if input.len() != input_len
        || input.iter().any(|value| !value.is_finite())
        || weights.input_channels != input_channels
        || weights.weight.dims != expected_dims
        || weights.weight.bytes.len()
            != checked_product("convolution weight bytes", weight_elements, 2)?
        || weights.bias.len() != weights.output_channels
        || weights.bias.iter().any(|value| !value.is_finite())
    {
        return Err("Invalid convolution tensor layout".into());
    }
    let output_height = input_height
        .checked_add(1)
        .ok_or_else(|| "convolution output height overflow".to_string())?
        / 2;
    let output_width = input_width
        .checked_add(1)
        .ok_or_else(|| "convolution output width overflow".to_string())?
        / 2;
    let output_len = checked_product(
        "convolution output",
        checked_product(
            "convolution output plane",
            weights.output_channels,
            output_height,
        )?,
        output_width,
    )?;
    resize_f32(output, "convolution output", output_len)?;

    for output_channel in 0..weights.output_channels {
        let plane_start = checked_product(
            "convolution output channel",
            output_channel,
            checked_product("convolution output spatial", output_height, output_width)?,
        )?;
        output[plane_start..plane_start + output_height * output_width]
            .fill(weights.bias[output_channel]);
    }
    if input.iter().all(|value| *value == 0.0) {
        return Ok((output_height, output_width));
    }

    let patch_len = checked_product("convolution patch", input_channels, 9)?;
    let mut patch = vec![crate::ops::f32_to_f16(0.0); patch_len];
    for output_y in 0..output_height {
        for output_x in 0..output_width {
            patch.fill(crate::ops::f32_to_f16(0.0));
            for input_channel in 0..input_channels {
                for kernel_y in 0..3 {
                    let padded_y = output_y * 2 + kernel_y;
                    if padded_y == 0 || padded_y > input_height {
                        continue;
                    }
                    let input_y = padded_y - 1;
                    for kernel_x in 0..3 {
                        let padded_x = output_x * 2 + kernel_x;
                        if padded_x == 0 || padded_x > input_width {
                            continue;
                        }
                        let input_x = padded_x - 1;
                        let input_index =
                            (input_channel * input_height + input_y) * input_width + input_x;
                        patch[(input_channel * 3 + kernel_y) * 3 + kernel_x] =
                            crate::ops::f32_to_f16(input[input_index]);
                    }
                }
            }
            for output_channel in 0..weights.output_channels {
                let weight_byte = output_channel * patch_len * 2;
                let sum = weights.bias[output_channel]
                    + dot_f16_f16_bytes(
                        &patch,
                        &weights.weight.bytes[weight_byte..weight_byte + patch_len * 2],
                        patch_len,
                    );
                if !sum.is_finite() {
                    return Err("Non-finite convolution output".into());
                }
                output[(output_channel * output_height + output_y) * output_width + output_x] = sum;
            }
        }
    }
    Ok((output_height, output_width))
}

/// Run `chunks` independent closures on the pool and return their results in
/// chunk order. Each chunk owns its slot, so workers never share an output
/// buffer and the order does not depend on completion order.
fn run_chunks_in_pool<T, F>(pool: &ComputePool, chunks: usize, process: F) -> Result<Vec<T>, String>
where
    T: Send,
    F: Fn(usize) -> Result<T, String> + Sync,
{
    let slots: Vec<std::sync::Mutex<Option<Result<T, String>>>> =
        (0..chunks).map(|_| std::sync::Mutex::new(None)).collect();
    pool.compute(|ith, nth| {
        let per = chunks.div_ceil(nth);
        let start = ith * per;
        let end = (start + per).min(chunks);
        for chunk in start..end {
            let result = process(chunk);
            *slots[chunk]
                .lock()
                .unwrap_or_else(|error| error.into_inner()) = Some(result);
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|error| error.into_inner())
                .expect("every chunk is assigned to a pool worker")
        })
        .collect()
}

fn flatten_conv_output(
    input: &[f32],
    channels: usize,
    mel_bins: usize,
    time: usize,
    output: &mut Vec<f32>,
) -> Result<(), String> {
    if channels == 0 || mel_bins == 0 || time == 0 {
        return Err("Convolution flatten dimensions must be non-zero".into());
    }
    let features = checked_product("convolution flattened features", channels, mel_bins)?;
    let len = checked_product("convolution flattened output", time, features)?;
    if input.len() != len || input.iter().any(|value| !value.is_finite()) {
        return Err("Invalid final convolution tensor".into());
    }
    resize_f32(output, "convolution flattened output", len)?;
    for time_index in 0..time {
        for channel in 0..channels {
            for mel in 0..mel_bins {
                let feature = channel * mel_bins + mel;
                output[time_index * features + feature] =
                    input[(channel * mel_bins + mel) * time + time_index];
            }
        }
    }
    Ok(())
}

fn apply_gelu(values: &mut [f32]) -> Result<(), String> {
    crate::ops::audio::transformer::apply_gelu_erf(values)
        .map_err(|_| "Non-finite convolution GELU output".to_string())
}

fn window_token_count(window: &MelWindow) -> Result<usize, String> {
    if window.frames == 0
        || window.frames > WINDOW_FRAMES
        || window.frames % CHUNK_FRAMES != 0
        || window.valid_frames == 0
        || window.valid_frames > window.frames
    {
        return Err("Invalid Mel window frame count".into());
    }
    let expected = checked_product("Mel window values", MEL_BINS, window.frames)?;
    if window.values.len() != expected || window.values.iter().any(|value| !value.is_finite()) {
        return Err("Invalid Mel window values".into());
    }
    // The upstream keeps only the valid post-convolution positions of every
    // chunk, so a window's token count is the sum of its chunks' valid
    // positions -- not the chunks' full thirteen each.
    let kept: usize = valid_chunk_positions(window)?.iter().sum();
    if kept == 0 {
        return Err("Mel window has no valid positions".into());
    }
    Ok(kept)
}

fn full_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, String> {
    let mut scores = reserved_f32("attention scores", tokens)?;
    let mut output = Vec::new();
    full_attention_exact_into(
        query,
        key,
        value,
        tokens,
        heads,
        head_dim,
        &mut scores,
        &mut output,
    )?;
    Ok(output)
}

fn add_position_embeddings(
    hidden: &mut AudioHidden,
    positions: &[f32],
    width: usize,
) -> Result<(), String> {
    let hidden_len = checked_product("positioned audio values", hidden.tokens, width)?;
    let minimum_positions = checked_product("audio position values", 13, width)?;
    if hidden.tokens == 0
        || width == 0
        || hidden.values.len() != hidden_len
        || positions.len() < minimum_positions
        || positions.len() % width != 0
        || hidden
            .values
            .iter()
            .chain(positions)
            .any(|value| !value.is_finite())
    {
        return Err("Invalid audio position tensors".into());
    }
    for token in 0..hidden.tokens {
        let position = token % 13;
        for lane in 0..width {
            let value = &mut hidden.values[token * width + lane];
            *value += positions[position * width + lane];
            if !value.is_finite() {
                return Err("Non-finite positioned audio value".into());
            }
        }
    }
    Ok(())
}

pub(in crate::models::qwen3) fn add_residual(
    hidden: &mut [f32],
    update: &[f32],
) -> Result<(), String> {
    if hidden.is_empty()
        || hidden.len() != update.len()
        || hidden.iter().chain(update).any(|value| !value.is_finite())
    {
        return Err("Invalid audio residual tensors".into());
    }
    // SIMD via `vec_add_into` (AVX2 / NEON / scalar fallback). The
    // post-add validation scans `hidden` once via the existing
    // SIMD-accelerated `iter().any(|v| !v.is_finite())` chain to
    // keep the NaN/Inf guard without per-element branching.
    vec_add_into(update, hidden);
    if hidden.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite audio residual".into());
    }
    Ok(())
}

fn audio_ffn(
    input: &[f32],
    rows: usize,
    up: &AudioLinear,
    down: &AudioLinear,
    pool: &ComputePool,
    scratch: &mut AudioScratch,
) -> Result<(), String> {
    if up.output != down.input || up.input != down.output {
        return Err("Invalid audio FFN shape".into());
    }
    up.project(
        input,
        rows,
        pool,
        &mut scratch.ffn_up,
        &mut scratch.q8,
        &mut scratch.scales,
    )?;
    apply_gelu_erf_exact(&mut scratch.ffn_up)?;
    down.project(
        &scratch.ffn_up,
        rows,
        pool,
        &mut scratch.ffn_down,
        &mut scratch.q8,
        &mut scratch.scales,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn audio_projector(
    input: &[f32],
    rows: usize,
    post_ln: &LayerNormWeights,
    first: &AudioLinear,
    second: &AudioLinear,
    epsilon: f32,
    pool: &ComputePool,
    scratch: &mut AudioScratch,
) -> Result<(), String> {
    if first.input != post_ln.weight.len()
        || first.output != second.input
        || post_ln.weight.len() != post_ln.bias.len()
    {
        return Err("Invalid audio projector shape".into());
    }
    layer_norm_rows(input, rows, post_ln, epsilon, &mut scratch.normed)?;
    first.project(
        &scratch.normed,
        rows,
        pool,
        &mut scratch.ffn_up,
        &mut scratch.q8,
        &mut scratch.scales,
    )?;
    apply_gelu_erf_exact(&mut scratch.ffn_up)?;
    second.project(
        &scratch.ffn_up,
        rows,
        pool,
        &mut scratch.projected,
        &mut scratch.q8,
        &mut scratch.scales,
    )
}

fn reserved_u8(name: &str, len: usize) -> Result<Vec<u8>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| format!("Failed to allocate {name}"))?;
    values.resize(len, 0);
    Ok(values)
}

pub(in crate::models::qwen3) fn static_tensor(
    source: &Arc<dyn TensorSource>,
    name: &str,
    dims: &[u64],
    kind: GGMLType,
) -> Result<&'static [u8], String> {
    let bytes = crate::core::tensor::typed_tensor_bytes(source.as_ref(), name, dims, kind)?;
    if matches!(kind, GGMLType::F16 | GGMLType::BF16)
        && bytes.chunks_exact(2).any(|bytes| {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            let value = if kind == GGMLType::F16 {
                f16_to_f32(bits)
            } else {
                bf16_to_f32(bits)
            };
            !value.is_finite()
        })
    {
        return Err(format!("Non-finite tensor values: {name}"));
    }
    // SAFETY: Qwen3AudioModel stores a strong Arc to this immutable TensorSource before every
    // lifetime-extended slice and never exposes unloading, so the bytes live until model drop.
    Ok(unsafe { std::mem::transmute::<&[u8], &'static [u8]>(bytes) })
}

pub(in crate::models::qwen3) fn load_f32_tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
) -> Result<Vec<f32>, String> {
    let bytes = crate::core::tensor::f32_tensor_bytes(source, name, dims)?;
    let values: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("four-byte chunk")))
        .collect();
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(format!("Invalid finite F32 tensor: {name}"));
    }
    Ok(values)
}

fn to_u64(value: usize, name: &str) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{name} does not fit u64"))
}

fn require_string(source: &dyn TensorSource, key: &str, expected: &str) -> Result<(), String> {
    match source.metadata(key) {
        Some(MetaValue::String(value)) if value == expected => Ok(()),
        _ => Err(format!(
            "Invalid Qwen3A metadata {key}: expected {expected}"
        )),
    }
}

fn require_bool(source: &dyn TensorSource, key: &str, expected: bool) -> Result<(), String> {
    match source.metadata(key) {
        Some(MetaValue::Bool(value)) if *value == expected => Ok(()),
        _ => Err(format!(
            "Invalid Qwen3A metadata {key}: expected {expected}"
        )),
    }
}

/// A metadata value that carries a shape.
///
/// The Qwen3-A family has more than one member -- the 0.6B tower and the
/// 1.7B one behind `dots.scribe-mini` -- so the widths and the depths are
/// read from the mmproj's own metadata instead of being pinned here.
fn read_u32(source: &dyn TensorSource, key: &str) -> Result<u32, String> {
    match source.metadata(key) {
        Some(MetaValue::Uint32(value)) if *value > 0 => Ok(*value),
        _ => Err(format!(
            "Invalid Qwen3A metadata {key}: expected a positive uint32"
        )),
    }
}

fn require_f32(source: &dyn TensorSource, key: &str, expected: f32) -> Result<(), String> {
    match source.metadata(key) {
        Some(MetaValue::Float32(value)) if *value == expected => Ok(()),
        _ => Err(format!(
            "Invalid Qwen3A metadata {key}: expected {expected}"
        )),
    }
}

fn require_tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
    ggml_type: GGMLType,
) -> Result<(), String> {
    // The contract is validated before any payload is read, so only the
    // metadata is checked here; the shared byte check measures the payload
    // when the tensor is actually loaded.
    crate::core::tensor::require_tensor_meta(source, name, dims, &[ggml_type]).map(|_| ())
}

fn require_audio_linear_tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
) -> Result<(), String> {
    // Metadata only: `validate_qwen3a_source` runs before any payload is
    // read, and `AudioLinear::load` measures the bytes when it loads them.
    let info = source
        .tensor_info(name)
        .ok_or_else(|| format!("Missing Qwen3A tensor: {name}"))?;
    if info.dims != dims || !matches!(info.ggml_type, GGMLType::Q8_0 | GGMLType::BF16) {
        return Err(format!(
            "Invalid Qwen3A audio linear {name}: shape {:?} type {:?}; expected {:?} Q8_0 or BF16",
            info.dims, info.ggml_type, dims
        ));
    }
    Ok(())
}

pub(crate) fn validate_qwen3a_source(
    source: &dyn TensorSource,
) -> Result<Qwen3AudioConfig, String> {
    require_string(source, "general.architecture", "clip")?;
    require_string(source, "general.type", "mmproj")?;
    require_bool(source, "clip.has_audio_encoder", true)?;
    require_string(source, "clip.audio.projector_type", "qwen3a")?;
    let hidden = usize::try_from(read_u32(source, "clip.audio.embedding_length")?)
        .map_err(|_| "clip.audio.embedding_length does not fit usize")?;
    let ffn = usize::try_from(read_u32(source, "clip.audio.feed_forward_length")?)
        .map_err(|_| "clip.audio.feed_forward_length does not fit usize")?;
    let layers = usize::try_from(read_u32(source, "clip.audio.block_count")?)
        .map_err(|_| "clip.audio.block_count does not fit usize")?;
    let heads = usize::try_from(read_u32(source, "clip.audio.attention.head_count")?)
        .map_err(|_| "clip.audio.attention.head_count does not fit usize")?;
    let mel_bins = usize::try_from(read_u32(source, "clip.audio.num_mel_bins")?)
        .map_err(|_| "clip.audio.num_mel_bins does not fit usize")?;
    let projection = usize::try_from(read_u32(source, "clip.audio.projection_dim")?)
        .map_err(|_| "clip.audio.projection_dim does not fit usize")?;
    require_f32(source, "clip.audio.attention.layer_norm_epsilon", 1e-5)?;

    // Every width below comes from the mmproj metadata, so the family's
    // other member (the 1.7B tower behind `dots.scribe-mini`: d_model 1024,
    // 24 layers, 16 heads, ffn 4096, projection 2048) loads through the
    // same path as the 0.6B one (896 / 18 / 14 / 3584 / 1024).
    let hidden_dim = to_u64(hidden, "audio hidden width")?;
    let ffn_dim = to_u64(ffn, "audio FFN width")?;
    let projection_dim = to_u64(projection, "audio projection width")?;
    let conv_width = to_u64(CONV_WIDTH, "audio convolution width")?;
    let conv_out_length = to_u64(CONV_OUT_LENGTH, "audio convolution output width")?;
    let position_count = to_u64(POSITION_COUNT, "audio position count")?;

    // The widths come from the metadata, so the tensors that encode them
    // are checked against it first: a tensor that drifted is reported
    // against the key it drifted from, not only against its own name.
    let mut expect_shape = |name: &str, dims: &[u64], key: &str| -> Result<(), String> {
        match source.tensor_info(name) {
            Some(info) if info.dims == dims => Ok(()),
            Some(info) => Err(format!(
                "Invalid Qwen3A tensor {name}: shape {:?}; expected {:?} (from {key})",
                info.dims, dims
            )),
            None => Err(format!("Missing Qwen3A tensor: {name}")),
        }
    };
    expect_shape(
        "a.post_ln.weight",
        &[hidden_dim],
        "clip.audio.embedding_length",
    )?;
    expect_shape(
        "a.blk.0.ffn_up.bias",
        &[ffn_dim],
        "clip.audio.feed_forward_length",
    )?;
    expect_shape(
        "mm.a.mlp.2.bias",
        &[projection_dim],
        "clip.audio.projection_dim",
    )?;

    for i in 0..layers {
        let prefix = format!("a.blk.{i}");
        for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
            require_audio_linear_tensor(
                source,
                &format!("{prefix}.{name}.weight"),
                &[hidden_dim, hidden_dim],
            )?;
            require_tensor(
                source,
                &format!("{prefix}.{name}.bias"),
                &[hidden_dim],
                GGMLType::F32,
            )?;
        }
        for name in ["ln1", "ln2"] {
            require_tensor(
                source,
                &format!("{prefix}.{name}.weight"),
                &[hidden_dim],
                GGMLType::F32,
            )?;
            require_tensor(
                source,
                &format!("{prefix}.{name}.bias"),
                &[hidden_dim],
                GGMLType::F32,
            )?;
        }
        require_audio_linear_tensor(
            source,
            &format!("{prefix}.ffn_up.weight"),
            &[hidden_dim, ffn_dim],
        )?;
        require_tensor(
            source,
            &format!("{prefix}.ffn_up.bias"),
            &[ffn_dim],
            GGMLType::F32,
        )?;
        require_audio_linear_tensor(
            source,
            &format!("{prefix}.ffn_down.weight"),
            &[ffn_dim, hidden_dim],
        )?;
        require_tensor(
            source,
            &format!("{prefix}.ffn_down.bias"),
            &[hidden_dim],
            GGMLType::F32,
        )?;
    }
    for (name, dims, ggml_type) in [
        (
            "a.position_embd.weight",
            &[hidden_dim, position_count][..],
            GGMLType::F32,
        ),
        (
            "a.conv2d.1.weight",
            &[3, 3, 1, conv_width][..],
            GGMLType::F16,
        ),
        ("a.conv2d.1.bias", &[1, 1, conv_width][..], GGMLType::F32),
        (
            "a.conv2d.2.weight",
            &[3, 3, conv_width, conv_width][..],
            GGMLType::F16,
        ),
        ("a.conv2d.2.bias", &[1, 1, conv_width][..], GGMLType::F32),
        (
            "a.conv2d.3.weight",
            &[3, 3, conv_width, conv_width][..],
            GGMLType::F16,
        ),
        ("a.conv2d.3.bias", &[1, 1, conv_width][..], GGMLType::F32),
        (
            "a.conv_out.weight",
            &[conv_out_length, hidden_dim][..],
            GGMLType::F16,
        ),
        ("a.post_ln.weight", &[hidden_dim][..], GGMLType::F32),
        ("a.post_ln.bias", &[hidden_dim][..], GGMLType::F32),
        ("mm.a.mlp.1.bias", &[hidden_dim][..], GGMLType::F32),
        ("mm.a.mlp.2.bias", &[projection_dim][..], GGMLType::F32),
    ] {
        require_tensor(source, name, dims, ggml_type)?;
    }
    require_audio_linear_tensor(source, "mm.a.mlp.1.weight", &[hidden_dim, hidden_dim])?;
    require_audio_linear_tensor(source, "mm.a.mlp.2.weight", &[hidden_dim, projection_dim])?;

    Ok(Qwen3AudioConfig {
        hidden,
        ffn,
        layers,
        heads,
        mel_bins,
        projection,
        epsilon: 1e-5,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{GGMLType, MetaValue, TensorInfo, TensorSource};
    use std::collections::HashMap;

    /// The tower's token count is the upstream's, position for position.
    ///
    /// The upstream keeps only the valid post-convolution positions of every
    /// chunk, so a recording of `frames` Mel frames becomes
    /// `13 * (frames / 100) + post_cnn_length(frames % 100)` positions.
    /// That is the same count the dots.scribe prompt uses for its audio
    /// slots -- and that count was checked against the upstream one value
    /// at a time (COMPLETED_NOTES §2.8).
    ///
    /// The tower's own count is computed the long way: the window is split
    /// into chunks of a hundred frames, each chunk's valid frames go
    /// through the three convolutions, and the padded positions are
    /// dropped.  The two have to agree for every recording length, or the
    /// audio slots would not line up with the embeddings.
    #[test]
    fn the_tower_keeps_the_upstreams_number_of_positions() {
        for frames in [
            1usize, 7, 8, 9, 16, 17, 50, 99, 100, 101, 200, 717, 799, 800, 801, 850, 1000, 1600,
            2000,
        ] {
            let mel = vec![0.0f32; MEL_BINS * frames];
            let windows = split_mel_windows(&mel, frames).expect("the windows");
            let tower: usize = windows
                .iter()
                .map(|window| {
                    valid_chunk_positions(window)
                        .expect("the positions")
                        .iter()
                        .sum::<usize>()
                })
                .sum();
            let (_, slots) = crate::models::dots_scribe::prompt::audio_span(frames)
                .expect("the upstream's slot count");
            assert_eq!(
                tower, slots,
                "the tower keeps {tower} positions for {frames} frames, the upstream {slots}"
            );
        }
    }

    /// The upstream's `_post_cnn_length`: three convolutions of kernel 3,
    /// stride 2 and padding 1.
    #[test]
    fn the_post_cnn_length_is_three_halvings() {
        assert_eq!(post_cnn_length(0), 0);
        assert_eq!(post_cnn_length(1), 1);
        assert_eq!(post_cnn_length(8), 1);
        assert_eq!(post_cnn_length(9), 2);
        assert_eq!(post_cnn_length(17), 3);
        assert_eq!(post_cnn_length(50), 7);
        assert_eq!(post_cnn_length(100), 13);
    }

    #[test]
    fn layer_norm_uses_weight_bias_and_population_variance() {
        let mut output = [0.0; 2];
        layer_norm(&[1.0, 3.0], &[2.0, 0.5], &[0.25, -0.25], 0.0, &mut output).unwrap();
        assert_eq!(output, [-1.75, 0.25]);
    }

    #[test]
    fn layer_norm_keeps_wide_near_constant_rows_centered() {
        let input = (0..896)
            .map(|index| 1.0 + ((index as f32) * 0.17).sin() * 1e-3)
            .collect::<Vec<_>>();
        let weight = vec![1.0; input.len()];
        let bias = vec![0.0; input.len()];
        let mut output = vec![0.0; input.len()];

        layer_norm(&input, &weight, &bias, 1e-5, &mut output).unwrap();

        let sum = output.iter().map(|value| f64::from(*value)).sum::<f64>();
        assert!(sum.abs() < 0.02, "normalized row sum was {sum}");
    }

    #[test]
    fn gelu_erf_keeps_zero_and_matches_fixed_values() {
        assert_eq!(gelu_erf(0.0), 0.0);
        assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_erf(-1.0) + 0.158_655_26).abs() < 1e-6);
    }

    #[test]
    fn gelu_erf_matches_ggml_libc_erff_bits() {
        let expected = [
            (-3.25, 3_136_671_360),
            (-1.0, 3_189_929_606),
            (-0.125, 3_177_613_494),
            (0.0, 0),
            (0.75, 1_058_307_280),
            (2.5, 1_075_773_863),
        ];
        for (input, bits) in expected {
            assert_eq!(gelu_erf(input).to_bits(), bits, "input {input}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn attention_softmax_uses_shared_ggml_reduction() {
        let mut actual = [-1.0, 0.0, 1.0, f32::NEG_INFINITY];
        let mut expected = actual;

        attention_softmax(&mut actual).unwrap();
        crate::ops::softmax_inplace(&mut expected);

        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }

    #[test]
    fn f16_projection_quantizes_input_and_uses_ggml_f16_dot() {
        let input = (0..32)
            .map(|index| (index as f32 - 15.0) * 0.17)
            .collect::<Vec<_>>();
        let weights = (0..32)
            .map(|index| crate::ops::f32_to_f16(0.9 - index as f32 * 0.031))
            .collect::<Vec<_>>();
        let weight_bytes = Box::leak(
            weights
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight_bytes,
                GGMLType::F16,
                32,
                1,
            )),
            input: 32,
            output: 1,
            bias: Vec::new(),
        };
        let input_f16 = input
            .iter()
            .map(|value| crate::ops::f32_to_f16(*value))
            .collect::<Vec<_>>();
        let pool = ComputePool::new(1);
        let mut output = Vec::new();

        linear
            .project_f16_with_pool(&input, 1, &mut output, false, &pool)
            .unwrap();

        // Tolerance: F16→F32 AVX2 conversion (`_mm256_cvtph_ps` in
        // `dot_f16_avx2`) and F16×F32 FMA accumulation (`matmul_f16_vs_f32_avx2`)
        // round slightly differently. The math is equivalent; both
        // kernels produce IEEE-754 results within a few ULP of each other
        // for the same inputs. We allow up to 4 ULP drift here.
        let actual = output[0].to_bits();
        let expected = crate::ops::dot_f16(&input_f16, &weights, 32).to_bits();
        let actual_f = f32::from_bits(actual);
        let expected_f = f32::from_bits(expected);
        let rel_diff = (actual_f - expected_f).abs() / expected_f.abs().max(1e-6);
        assert!(
            rel_diff < 1e-3,
            "F16 projection rel drift {actual_f} vs {expected_f} (rel {rel_diff})"
        );
    }

    #[test]
    fn bf16_projection_uses_native_bf16_weights() {
        let weight_bytes = Box::leak(
            [1.0f32, 2.0, 3.0, 4.0]
                .into_iter()
                .flat_map(|value| crate::ops::f32_to_bf16(value).to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight_bytes,
                GGMLType::BF16,
                2,
                2,
            )),
            input: 2,
            output: 2,
            bias: vec![0.5, -0.5],
        };
        let mut output = Vec::new();
        linear.project_dense(&[1.0, 2.0], 1, &mut output).unwrap();
        assert_eq!(output, [5.5, 10.5]);
    }

    #[test]
    fn f16_projection_adds_optional_bias_even_for_zero_input() {
        let weight: &'static [u8] = Box::leak(
            crate::ops::f32_to_f16(2.0)
                .to_le_bytes()
                .to_vec()
                .into_boxed_slice(),
        );
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight,
                GGMLType::F16,
                1,
                1,
            )),
            input: 1,
            output: 1,
            bias: vec![0.25],
        };
        let pool = ComputePool::new(1);
        let mut output = Vec::new();

        linear
            .project_f16_with_pool(&[0.0], 1, &mut output, false, &pool)
            .unwrap();

        assert_eq!(output, [0.25]);
    }

    #[test]
    fn full_attention_is_bidirectional() {
        let output = full_attention(
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0],
            &[1.0, 2.0, 3.0, 4.0],
            2,
            1,
            2,
        )
        .unwrap();
        assert!((output[0] - 1.660_476_9).abs() < 1e-5);
        assert!((output[1] - 2.660_477).abs() < 1e-5);
        assert!((output[2] - 2.339_523).abs() < 1e-5);
        assert!((output[3] - 3.339_523).abs() < 1e-5);
    }

    /// The attention reduces the values like ggml's f32 dot.
    ///
    /// The order ggml uses is the four-accumulator one, and
    /// `dot_f32_reference_order` is that order written down so that every
    /// architecture computes it the same way. The machine's own `dot_f32`
    /// is **not** that order on every architecture: on x86 with AVX2 and
    /// FMA it is (its eight lanes and its horizontal sum are the ones the
    /// reference order spells out), and on aarch64 the NEON kernel groups
    /// the elements into sixteen lanes instead of eight, so the rounding
    /// differs by a few ULP.
    ///
    /// The attention is the *exact* one -- the one the device's shader
    /// transcribes -- so it reduces with the reference order on purpose:
    /// the host and the device have to agree bit for bit on the tower
    /// (COMPLETED_NOTES §1.15), and that has to hold on every architecture,
    /// not only on the one whose `dot_f32` happens to be the reference order.
    #[test]
    fn full_attention_reduces_values_like_ggml_f32_dot() {
        let tokens = 104;
        let query = vec![0.0; tokens];
        let key = vec![0.0; tokens];
        let value = (0..tokens)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) * 0.03125)
            .collect::<Vec<_>>();
        let mut probabilities = vec![0.0; tokens];
        attention_softmax_exact(&mut probabilities).unwrap();
        let expected = dot_f32_reference_order(&probabilities, &value, tokens);

        let output = full_attention(&query, &key, &value, tokens, 1, 1).unwrap();

        assert_eq!(output[0].to_bits(), expected.to_bits());
    }

    #[test]
    fn value_head_transpose_preserves_key_order() {
        let value = [
            1.0, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0, 5.0, 6.0, 50.0, 60.0,
        ];
        let mut columns = vec![0.0; 6];

        transpose_value_head(&value, 3, 4, 1, 2, &mut columns);

        assert_eq!(columns, [10.0, 30.0, 50.0, 20.0, 40.0, 60.0]);
    }

    fn q8_identity(width: usize) -> &'static [u8] {
        assert_eq!(width % 32, 0);
        let blocks = width / 32;
        let mut bytes = vec![0; width * blocks * 34];
        for row in 0..width {
            let block = row / 32;
            let offset = (row * blocks + block) * 34;
            bytes[offset..offset + 2]
                .copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
            bytes[offset + 2 + row % 32] = 1;
        }
        Box::leak(bytes.into_boxed_slice())
    }

    fn q8_identity_linear(width: usize) -> AudioLinear {
        AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                q8_identity(width),
                GGMLType::Q8_0,
                width,
                width,
            )),
            input: width,
            output: width,
            bias: vec![0.0; width],
        }
    }

    #[test]
    fn q8_worker_output_partitions_are_disjoint_and_complete() {
        let partitions: Vec<_> = (0..4)
            .filter_map(|thread| q8_worker_output_partition(10, thread, 4))
            .collect();

        assert_eq!(partitions, vec![0..3, 3..6, 6..9, 9..10]);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn ggml_q8_chunks_select_nrc1_then_nrc2_for_asr_rows() {
        let (output_chunk, input_chunk) = ggml_q8_chunk_shape(896, 104, 8);
        assert_eq!((output_chunk, input_chunk), (16, 15));
        assert_eq!((0..104).filter(|row| row / input_chunk < 6).count(), 90);
        assert_eq!(104 - 6 * input_chunk, 14);
    }

    #[test]
    fn audio_ffn_is_up_gelu_down_not_gated() {
        let up = q8_identity_linear(32);
        let down = q8_identity_linear(32);
        let mut input = vec![0.0; 32];
        input[0] = 2.0;
        let pool = crate::core::thread_pool::ComputePool::new(1);
        let mut scratch = AudioScratch::new(1, 32, 32, 32).unwrap();

        audio_ffn(&input, 1, &up, &down, &pool, &mut scratch).unwrap();

        assert!((scratch.ffn_down[0] - 1.954_5).abs() < 2e-3);
        assert!(scratch.ffn_down[1..].iter().all(|value| *value == 0.0));
    }

    #[test]
    fn position_embedding_repeats_for_each_thirteen_token_chunk() {
        let hidden = 4;
        let mut audio = AudioHidden {
            values: vec![0.0; 26 * hidden],
            tokens: 26,
        };
        let mut positions = vec![0.0; 1500 * hidden];
        for position in 0..1500 {
            positions[position * hidden] = position as f32;
        }

        add_position_embeddings(&mut audio, &positions, hidden).unwrap();

        assert_eq!(audio.values.len(), 26 * hidden);
        assert_eq!(
            audio
                .values
                .chunks_exact(hidden)
                .map(|row| row[0] as usize)
                .collect::<Vec<_>>(),
            (0..13).chain(0..13).collect::<Vec<_>>()
        );
    }

    #[test]
    fn projector_is_post_ln_then_linear_gelu_linear() {
        let width = 32;
        let post_ln = LayerNormWeights {
            weight: vec![1.0; width],
            bias: vec![0.0; width],
        };
        let first = q8_identity_linear(width);
        let second = q8_identity_linear(width);
        let input: Vec<f32> = (0..width)
            .map(|index| if index % 2 == 0 { -2.0 } else { 2.0 })
            .collect();
        let pool = crate::core::thread_pool::ComputePool::new(1);
        let mut scratch = AudioScratch::new(1, width, width, width).unwrap();

        audio_projector(
            &input,
            1,
            &post_ln,
            &first,
            &second,
            0.0,
            &pool,
            &mut scratch,
        )
        .unwrap();

        for (actual, expected) in scratch
            .projected
            .iter()
            .zip([-0.158_655_26, 0.841_344_7].into_iter().cycle())
        {
            assert!((actual - expected).abs() < 2e-3, "{actual} != {expected}");
        }
    }

    fn zero_q8_linear(input: usize, output: usize) -> AudioLinear {
        let bytes = output * (input / 32) * 34;
        let weight = Box::leak(vec![0; bytes].into_boxed_slice());
        AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight,
                GGMLType::Q8_0,
                input,
                output,
            )),
            input,
            output,
            bias: vec![0.0; output],
        }
    }

    fn zero_conv(
        input_channels: usize,
        output_channels: usize,
        bytes: &'static [u8],
    ) -> Conv2dWeights {
        Conv2dWeights {
            weight: F16Tensor {
                bytes,
                dims: vec![3, 3, input_channels as u64, output_channels as u64],
            },
            bias: vec![0.0; output_channels],
            input_channels,
            output_channels,
        }
    }

    fn synthetic_audio_model() -> Qwen3AudioModel {
        let hidden = 32;
        let shared_conv: &'static [u8] =
            Box::leak(vec![0; 3 * 3 * 480 * 480 * 2].into_boxed_slice());
        let norm = || LayerNormWeights {
            weight: vec![1.0; hidden],
            bias: vec![0.0; hidden],
        };
        Qwen3AudioModel {
            source: Arc::new(MapTensorSource::default()),
            config: Qwen3AudioConfig {
                hidden,
                ffn: hidden,
                layers: 1,
                heads: 1,
                mel_bins: MEL_BINS,
                projection: hidden,
                epsilon: 1e-5,
            },
            pool: Arc::new(crate::core::thread_pool::ComputePool::new(1)),
            conv: [
                zero_conv(
                    1,
                    480,
                    Box::leak(vec![0; 3 * 3 * 480 * 2].into_boxed_slice()),
                ),
                zero_conv(480, 480, shared_conv),
                zero_conv(480, 480, shared_conv),
            ],
            conv_out: AudioLinear {
                weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                    Box::leak(vec![0; 7680 * hidden * 2].into_boxed_slice()),
                    GGMLType::F16,
                    7680,
                    hidden,
                )),
                input: 7680,
                output: hidden,
                bias: Vec::new(),
            },
            positions: vec![0.0; 1500 * hidden],
            layers: vec![AudioTransformerLayer {
                ln1: norm(),
                q: zero_q8_linear(hidden, hidden),
                k: zero_q8_linear(hidden, hidden),
                v: zero_q8_linear(hidden, hidden),
                output: zero_q8_linear(hidden, hidden),
                ln2: norm(),
                up: zero_q8_linear(hidden, hidden),
                down: zero_q8_linear(hidden, hidden),
            }],
            post_ln: norm(),
            projector_1: zero_q8_linear(hidden, hidden),
            projector_2: zero_q8_linear(hidden, hidden),
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(None),
            encoded_window_tokens: std::sync::Mutex::new(Vec::new()),
        }
    }

    #[test]
    fn two_mel_chunks_produce_twenty_six_projected_rows() {
        let model = synthetic_audio_model();
        let windows = split_mel_windows(&vec![0.0; MEL_BINS * 200], 200).unwrap();

        let embeddings = model.encode(&windows).unwrap();

        assert_eq!(embeddings.tokens, 26);
        assert_eq!(embeddings.dim, 32);
        assert_eq!(embeddings.values.len(), 26 * 32);
    }

    #[test]
    fn nine_hundred_frames_keep_attention_windows_separate() {
        let model = synthetic_audio_model();
        let windows = split_mel_windows(&vec![0.0; MEL_BINS * 900], 900).unwrap();

        let embeddings = model.encode(&windows).unwrap();

        assert_eq!(embeddings.tokens, 104 + 13);
        assert_eq!(embeddings.values.len(), (104 + 13) * 32);
        assert_eq!(*model.encoded_window_tokens.lock().unwrap(), vec![104, 13]);
        assert!(model
            .encoded_window_tokens
            .lock()
            .unwrap()
            .iter()
            .all(|tokens| *tokens < 117));
    }

    fn append_wav_chunk(bytes: &mut Vec<u8>, id: &[u8; 4], chunk: &[u8]) {
        bytes.extend_from_slice(id);
        bytes.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        bytes.extend_from_slice(chunk);
        if chunk.len() & 1 != 0 {
            bytes.push(0);
        }
    }

    fn pcm16_wav(samples: &[i16], extra_chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut bytes = b"RIFF\0\0\0\0WAVE".to_vec();
        let mut format = Vec::new();
        format.extend_from_slice(&1u16.to_le_bytes());
        format.extend_from_slice(&1u16.to_le_bytes());
        format.extend_from_slice(&16_000u32.to_le_bytes());
        format.extend_from_slice(&32_000u32.to_le_bytes());
        format.extend_from_slice(&2u16.to_le_bytes());
        format.extend_from_slice(&16u16.to_le_bytes());
        append_wav_chunk(&mut bytes, b"fmt ", &format);
        for (id, chunk) in extra_chunks {
            append_wav_chunk(&mut bytes, id, chunk);
        }
        let pcm: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        append_wav_chunk(&mut bytes, b"data", &pcm);
        let riff_len = u32::try_from(bytes.len() - 8).unwrap();
        bytes[4..8].copy_from_slice(&riff_len.to_le_bytes());
        bytes
    }

    fn reference_pad(samples: &[f32]) -> Vec<f32> {
        let mut padded = vec![0.0; samples.len() + 400];
        padded[200..200 + samples.len()].copy_from_slice(samples);
        for i in 0..200 {
            if 200 - i < samples.len() {
                padded[i] = samples[200 - i];
            }
            if let Some(source) = samples.len().checked_sub(2 + i) {
                padded[200 + samples.len() + i] = samples[source];
            }
        }
        padded
    }

    fn reference_mel_hz(mel: f64) -> f64 {
        let min_log_hz = 1_000.0;
        let min_log_mel = min_log_hz / (200.0 / 3.0);
        if mel >= min_log_mel {
            min_log_hz * ((mel - min_log_mel) * (6.4f64.ln() / 27.0)).exp()
        } else {
            mel * (200.0 / 3.0)
        }
    }

    fn reference_log_mel_frame(samples: &[f32], frame: usize) -> Vec<f32> {
        let padded = reference_pad(samples);
        let start = frame * 160;
        let mut power = vec![0.0f64; 201];
        for (bin, output) in power.iter_mut().enumerate() {
            let mut real = 0.0;
            let mut imaginary = 0.0;
            for (i, sample) in padded[start..start + 400].iter().enumerate() {
                let window = 0.5f64 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / 400.0).cos());
                let angle = -2.0 * std::f64::consts::PI * bin as f64 * i as f64 / 400.0;
                real += f64::from(*sample) * window * angle.cos();
                imaginary += f64::from(*sample) * window * angle.sin();
            }
            *output = real * real + imaginary * imaginary;
        }

        let max_mel = 15.0 + (8.0f64).ln() / (6.4f64.ln() / 27.0);
        let mel_hz: Vec<f64> = (0..130)
            .map(|i| reference_mel_hz(max_mel * i as f64 / 129.0))
            .collect();
        (0..128)
            .map(|mel| {
                let lower_width = mel_hz[mel + 1] - mel_hz[mel];
                let upper_width = mel_hz[mel + 2] - mel_hz[mel + 1];
                let norm = 2.0 / (mel_hz[mel + 2] - mel_hz[mel]);
                let sum = power
                    .iter()
                    .enumerate()
                    .map(|(bin, value)| {
                        let hz = bin as f64 * 16_000.0 / 400.0;
                        let weight = ((hz - mel_hz[mel]) / lower_width)
                            .min((mel_hz[mel + 2] - hz) / upper_width)
                            .max(0.0);
                        value * weight * norm
                    })
                    .sum::<f64>();
                sum.max(5.960464477539063e-8).log10() as f32
            })
            .collect()
    }

    #[test]
    fn conv2d_stride2_padding_and_layout_are_exact() {
        let weight_bytes: &'static [u8] = Box::leak(
            (0..9)
                .flat_map(|_| half::f16::from_f32(1.0).to_bits().to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let weights = Conv2dWeights {
            weight: F16Tensor {
                bytes: weight_bytes,
                dims: vec![3, 3, 1, 1],
            },
            bias: vec![0.5],
            input_channels: 1,
            output_channels: 1,
        };
        let mut output = Vec::new();

        let (height, width) = conv2d_stride2_padding1(
            &(1..=9).map(|value| value as f32).collect::<Vec<_>>(),
            1,
            3,
            3,
            &weights,
            &mut output,
        )
        .unwrap();

        assert_eq!((height, width), (2, 2));
        assert_eq!(output, vec![12.5, 16.5, 24.5, 28.5]);
    }

    /// Layout verification: tests what the conv2d actually does with the byte slice
    /// `bytes[oc * patch_len * 2 ..]`. Each `(ky, kx, ic, oc)` weight is encoded
    /// at offset `(oc * patch_len + ic * 9 + ky * 3 + kx) * 2`, i.e. the byte
    /// layout for fixed `oc` matches the patch order `[ic, ky, kx]`.
    ///
    /// We compare against a brute-force reference that computes the convolution
    /// formula directly using `bytes[oc * patch_len + ic * 9 + ky * 3 + kx]`.
    /// If the test passes, the conv2d is consistent with this layout. If it
    /// fails, we know exactly which byte indexing the conv2d actually uses.
    #[test]
    fn conv2d_layout_matches_oc_ic_ky_kx_byte_order() {
        for &(ic_count, oc_count) in &[(1_usize, 4_usize), (2, 3), (3, 2)] {
            const H: usize = 5;
            const W: usize = 5;
            let ic = ic_count;
            let oc = oc_count;
            let patch_len = ic * 9;
            let byte_len = oc * patch_len * 2;

            let mut bytes = vec![0u8; byte_len];
            for oc_idx in 0..oc {
                for ic_idx in 0..ic {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let linear = oc_idx * patch_len + ic_idx * 9 + ky * 3 + kx;
                            let value =
                                ((ky * 9 + kx * 3 + ic_idx * 7 + oc_idx * 11) as f32) * 0.125;
                            let bits = crate::ops::f32_to_f16(value);
                            bytes[linear * 2] = (bits & 0xff) as u8;
                            bytes[linear * 2 + 1] = (bits >> 8) as u8;
                        }
                    }
                }
            }
            let weights = Conv2dWeights {
                weight: F16Tensor {
                    bytes: Box::leak(bytes.into_boxed_slice()),
                    dims: vec![3, 3, ic as u64, oc as u64],
                },
                bias: vec![0.0; oc],
                input_channels: ic,
                output_channels: oc,
            };

            let input: Vec<f32> = (0..ic * H * W).map(|i| i as f32).collect();
            let mut actual = Vec::new();
            let (out_h, out_w) =
                conv2d_stride2_padding1(&input, ic, H, W, &weights, &mut actual).unwrap();

            // Brute-force reference using the SAME byte layout as our encoding.
            let mut expected = vec![0.0f32; oc * out_h * out_w];
            for oc_idx in 0..oc {
                for oy in 0..out_h {
                    for ox in 0..out_w {
                        let mut sum = 0.0f32;
                        for ic_idx in 0..ic {
                            for ky in 0..3 {
                                let py = oy * 2 + ky;
                                if py == 0 || py > H {
                                    continue;
                                }
                                let iy = py - 1;
                                for kx in 0..3 {
                                    let px = ox * 2 + kx;
                                    if px == 0 || px > W {
                                        continue;
                                    }
                                    let ix = px - 1;
                                    let input_idx = (ic_idx * H + iy) * W + ix;
                                    let linear = oc_idx * patch_len + ic_idx * 9 + ky * 3 + kx;
                                    let bits = u16::from_le_bytes([
                                        weights.weight.bytes[linear * 2],
                                        weights.weight.bytes[linear * 2 + 1],
                                    ]);
                                    let weight = crate::ops::f16_to_f32(bits);
                                    sum += input[input_idx] * weight;
                                }
                            }
                        }
                        expected[(oc_idx * out_h + oy) * out_w + ox] = sum;
                    }
                }
            }

            assert_eq!(
                actual.len(),
                expected.len(),
                "[ic={ic}, oc={oc}] output shape mismatch"
            );
            for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                let diff = (a - e).abs();
                assert!(
                    diff < 1e-2,
                    "[ic={ic}, oc={oc}] mismatch at index {i}: actual={a}, expected={e}, diff={diff}",
                );
            }
        }
    }

    #[test]
    fn f16_convolution_quantizes_the_input_patch_like_ggml() {
        let weights = Conv2dWeights {
            weight: F16Tensor {
                bytes: Box::leak(filled_f16(9, 1.0).into_boxed_slice()),
                dims: vec![3, 3, 1, 1],
            },
            bias: vec![0.0],
            input_channels: 1,
            output_channels: 1,
        };
        let mut output = Vec::new();

        conv2d_stride2_padding1(&[1.000_3], 1, 1, 1, &weights, &mut output).unwrap();

        assert_eq!(output, vec![f16_to_f32(crate::ops::f32_to_f16(1.000_3))]);
    }

    #[test]
    fn f16_convolution_uses_ggml_f16_dot_reduction() {
        let input = (0..32)
            .map(|index| (index as f32 - 15.0) * 0.17)
            .collect::<Vec<_>>();
        let weight_values = (0..32)
            .map(|index| 0.9 - index as f32 * 0.031)
            .collect::<Vec<_>>();
        let mut weight_bits = vec![crate::ops::f32_to_f16(0.0); 9 * 32];
        let mut patch_bits = vec![crate::ops::f32_to_f16(0.0); 9 * 32];
        for channel in 0..32 {
            weight_bits[channel * 9 + 4] = crate::ops::f32_to_f16(weight_values[channel]);
            patch_bits[channel * 9 + 4] = crate::ops::f32_to_f16(input[channel]);
        }
        let weights = Conv2dWeights {
            weight: F16Tensor {
                bytes: Box::leak(
                    weight_bits
                        .iter()
                        .flat_map(|bits| bits.to_le_bytes())
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                ),
                dims: vec![3, 3, 32, 1],
            },
            bias: vec![0.0],
            input_channels: 32,
            output_channels: 1,
        };
        let mut output = Vec::new();

        conv2d_stride2_padding1(&input, 32, 1, 1, &weights, &mut output).unwrap();

        assert_eq!(
            output[0].to_bits(),
            crate::ops::dot_f16(&patch_bits, &weight_bits, 288).to_bits()
        );
    }

    #[test]
    fn conv_output_flattens_channel_then_mel_per_time() {
        let channels = 480;
        let mel_bins = 16;
        let time = 13;
        let nchw_index = |batch: usize, channel: usize, mel: usize, time_index: usize| {
            (((batch * channels + channel) * mel_bins + mel) * time) + time_index
        };
        let source: Vec<f32> = (0..channels * mel_bins * time)
            .map(|index| index as f32)
            .collect();
        let mut flattened = Vec::new();

        flatten_conv_output(&source, channels, mel_bins, time, &mut flattened).unwrap();

        for time_index in 0..time {
            for channel in 0..channels {
                for mel in 0..mel_bins {
                    let feature = channel * 16 + mel;
                    assert_eq!(
                        flattened[time_index * 7680 + feature],
                        source[nchw_index(0, channel, mel, time_index)]
                    );
                }
            }
        }
    }

    #[test]
    fn conv2d_rejects_malformed_shapes_and_overflow() {
        let weights = Conv2dWeights {
            weight: F16Tensor {
                bytes: &[0; 18],
                dims: vec![3, 3, 1, 1],
            },
            bias: vec![0.0],
            input_channels: 1,
            output_channels: 1,
        };
        let mut output = Vec::new();

        assert!(conv2d_stride2_padding1(&[], 1, 3, 3, &weights, &mut output).is_err());
        assert!(flatten_conv_output(&[], usize::MAX, 2, 2, &mut output).is_err());
    }

    #[test]
    fn audio_linear_loader_accepts_only_fixed_q8_names() {
        // The window follows the loaded tower's depth: the 0.6B tower has 18
        // layers, the 1.7B one behind `dots.scribe-mini` has 24.
        assert!(is_q8_audio_linear("a.blk.0.attn_q.weight", 18));
        assert!(is_q8_audio_linear("a.blk.17.ffn_down.weight", 18));
        assert!(!is_q8_audio_linear("a.blk.18.attn_q.weight", 18));
        assert!(is_q8_audio_linear("a.blk.18.attn_q.weight", 24));
        assert!(is_q8_audio_linear("a.blk.23.ffn_down.weight", 24));
        assert!(!is_q8_audio_linear("a.blk.24.attn_q.weight", 24));
        assert!(is_q8_audio_linear("mm.a.mlp.2.weight", 18));
        assert!(!is_q8_audio_linear("a.blk.x.attn_q.weight", 18));
        assert!(!is_q8_audio_linear("a.blk.0.other.weight", 18));
    }

    #[test]
    fn convolution_uses_erf_gelu() {
        let mut values = vec![-1.0, 0.0, 1.0, 2.0];
        apply_gelu(&mut values).unwrap();
        for (actual, expected) in values.iter().zip([-0.15865526, 0.0, 0.8413448, 1.9544997]) {
            assert!((actual - expected).abs() <= 3e-7, "{actual} != {expected}");
        }
    }

    #[test]
    fn periodic_hann_matches_llama_libc_cosf_bits() {
        let hann = periodic_hann_window();
        for (index, expected) in [
            (0, 0x00000000),
            (1, 0x38816000),
            (2, 0x39815c00),
            (26, 0x3d287040),
            (62, 0x3e60369c),
            (100, 0x3f000000),
            (199, 0x3f7ffbf5),
            (200, 0x3f800000),
            (201, 0x3f7ffbf5),
            (399, 0x38816000),
        ] {
            assert_eq!(hann[index].to_bits(), expected, "Hann index {index}");
        }
    }

    #[test]
    fn wav_valid_pcm_and_unknown_chunks_decode() {
        let bytes = pcm16_wav(&[-32768, 0, 32767], &[(b"JUNK", vec![7])]);
        let samples = decode_pcm16_wav(&bytes).unwrap();
        assert_eq!(samples, vec![-1.0, 0.0, 32767.0 / 32768.0]);

        let bytes = pcm16_wav(&[1], &[(b"LIST", vec![1, 2]), (b"JUNK", vec![7])]);
        assert_eq!(decode_pcm16_wav(&bytes).unwrap(), vec![1.0 / 32768.0]);
    }

    #[test]
    fn wav_truncated_headers_chunks_and_padding_are_invalid() {
        let mut riff = pcm16_wav(&[1], &[]);
        riff.pop();
        assert!(matches!(
            decode_pcm16_wav(&riff),
            Err(AsrAudioError::Invalid(_))
        ));

        let mut header = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        let len = u32::try_from(header.len() - 8).unwrap();
        header[4..8].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(
            decode_pcm16_wav(&header),
            Err(AsrAudioError::Invalid(_))
        ));

        let mut chunk = b"RIFF\0\0\0\0WAVEdata\x08\0\0\0\x01".to_vec();
        let len = u32::try_from(chunk.len() - 8).unwrap();
        chunk[4..8].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(
            decode_pcm16_wav(&chunk),
            Err(AsrAudioError::Invalid(_))
        ));

        let mut padding = b"RIFF\0\0\0\0WAVEJUNK\x01\0\0\0\x01".to_vec();
        let len = u32::try_from(padding.len() - 8).unwrap();
        padding[4..8].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(
            decode_pcm16_wav(&padding),
            Err(AsrAudioError::Invalid(_))
        ));
    }

    #[test]
    fn wav_recognizable_truncated_riff_header_is_invalid() {
        for bytes in [
            b"RIFF".as_slice(),
            b"RIFF\0\0\0\0".as_slice(),
            b"RIFF\0\0\0\0WAV".as_slice(),
        ] {
            assert!(matches!(
                decode_pcm16_wav(bytes),
                Err(AsrAudioError::Invalid(_))
            ));
        }
        assert!(matches!(
            decode_pcm16_wav(b"NOPE\0\0\0\0WAVE"),
            Err(AsrAudioError::Unsupported(_))
        ));
    }

    #[test]
    fn wav_duplicate_required_chunks_are_invalid() {
        let format = vec![1, 0, 1, 0, 0x80, 0x3e, 0, 0, 0, 0x7d, 0, 0, 2, 0, 16, 0];
        assert!(matches!(
            decode_pcm16_wav(&pcm16_wav(&[1], &[(b"fmt ", format)])),
            Err(AsrAudioError::Invalid(_))
        ));
        assert!(matches!(
            decode_pcm16_wav(&pcm16_wav(&[1], &[(b"data", vec![0, 0])])),
            Err(AsrAudioError::Invalid(_))
        ));
    }

    #[test]
    fn wav_unsupported_format_contract_is_rejected() {
        for (offset, bytes) in [
            (20, 3u16.to_le_bytes().to_vec()),
            (22, 2u16.to_le_bytes().to_vec()),
            (24, 8_000u32.to_le_bytes().to_vec()),
            (28, 16_000u32.to_le_bytes().to_vec()),
            (32, 4u16.to_le_bytes().to_vec()),
            (34, 8u16.to_le_bytes().to_vec()),
        ] {
            let mut wav = pcm16_wav(&[1], &[]);
            wav[offset..offset + bytes.len()].copy_from_slice(&bytes);
            assert!(matches!(
                decode_pcm16_wav(&wav),
                Err(AsrAudioError::Unsupported(_))
            ));
        }

        assert!(matches!(
            decode_pcm16_wav(b"not a wave"),
            Err(AsrAudioError::Unsupported(_))
        ));
    }

    #[test]
    fn wav_odd_and_empty_pcm_are_invalid() {
        let mut odd = pcm16_wav(&[1], &[]);
        odd[40..44].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_pcm16_wav(&odd),
            Err(AsrAudioError::Invalid(_))
        ));
        assert!(matches!(
            decode_pcm16_wav(&pcm16_wav(&[], &[])),
            Err(AsrAudioError::Invalid(_))
        ));
    }

    #[test]
    fn silence_impulse_and_440hz_have_pinned_mel_shapes() {
        let silence = vec![0.0; 16_000];
        let impulse = {
            let mut values = vec![0.0; 16_000];
            values[8_000] = 1.0;
            values
        };
        let tone: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();

        for (samples, reference_frame) in [(&silence, 0), (&impulse, 50), (&tone, 0)] {
            let expected = reference_log_mel_frame(samples, reference_frame);
            let actual = compute_log_mel(samples).unwrap();
            assert_eq!(actual.frames, 101);
            assert_eq!(actual.raw.len(), 128 * 101);
            assert_eq!(actual.normalized.len(), 128 * 101);
            assert!(actual
                .raw
                .iter()
                .chain(&actual.normalized)
                .all(|value| value.is_finite()));
            for mel in 0..128 {
                assert!(
                    (actual.raw[mel * actual.frames + reference_frame] - expected[mel]).abs()
                        <= 5e-5,
                    "mel {mel}: actual {}, expected {}",
                    actual.raw[mel * actual.frames + reference_frame],
                    expected[mel]
                );
            }
            let global_max = actual.raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let threshold = f64::from(global_max) - 8.0;
            for (raw, normalized) in actual.raw.iter().zip(&actual.normalized) {
                let raw = if f64::from(*raw) < threshold {
                    threshold as f32
                } else {
                    *raw
                };
                assert_eq!(*normalized, ((f64::from(raw) + 4.0) / 4.0) as f32);
            }
        }
    }

    #[test]
    fn short_audio_reflection_padding_uses_the_reference_zero_fallback() {
        for samples in [
            &[7.0][..],
            &(0..199).map(|i| i as f32).collect::<Vec<_>>()[..],
        ] {
            let actual = reflect_pad(samples).unwrap();
            assert_eq!(actual, reference_pad(samples));
            for i in 0..200 {
                let expected_start = samples.get(200 - i).copied().unwrap_or(0.0);
                let expected_end = samples
                    .len()
                    .checked_sub(2 + i)
                    .map(|source| samples[source])
                    .unwrap_or(0.0);
                assert_eq!(actual[i], expected_start);
                assert_eq!(actual[200 + samples.len() + i], expected_end);
            }
            let log_mel = compute_log_mel(samples).unwrap();
            assert_eq!(log_mel.frames, samples.len() / 160 + 1);
            assert!(log_mel.raw.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn mel_windows_use_800_100_boundaries_and_zero_padding() {
        for (frames, expected_frames) in [
            (1, vec![100]),
            (100, vec![100]),
            (101, vec![200]),
            (800, vec![800]),
            (801, vec![800, 100]),
        ] {
            let normalized: Vec<f32> = (0..128)
                .flat_map(|mel| (0..frames).map(move |frame| (mel * 10_000 + frame + 1) as f32))
                .collect();
            let windows = split_mel_windows(&normalized, frames).unwrap();
            assert_eq!(
                windows
                    .iter()
                    .map(|window| window.frames)
                    .collect::<Vec<_>>(),
                expected_frames
            );

            let mut source_frame = 0;
            for window in windows {
                assert_eq!(window.values.len(), 128 * window.frames);
                for mel in 0..128 {
                    for frame in 0..window.valid_frames {
                        assert_eq!(
                            window.values[mel * window.frames + frame],
                            normalized[mel * frames + source_frame + frame]
                        );
                    }
                    assert!(window.values
                        [mel * window.frames + window.valid_frames..(mel + 1) * window.frames]
                        .iter()
                        .all(|value| *value == 0.0));
                }
                source_frame += window.valid_frames;
            }
            assert_eq!(source_frame, frames);
        }

        assert!(matches!(
            log_mel_windows(&[]),
            Err(AsrAudioError::Invalid(_))
        ));
        assert!(matches!(
            log_mel_windows(&[f32::NAN]),
            Err(AsrAudioError::Invalid(_))
        ));
    }

    #[test]
    fn finite_audio_power_overflow_is_invalid() {
        assert!(matches!(
            compute_log_mel(&[1.0e20]),
            Err(AsrAudioError::Invalid(_))
        ));
    }

    /// Reproduce the audio-tower parity trace against a real mmproj.
    ///
    /// This is intentionally ignored: it needs the Search-ASR mmproj
    /// (1.2 GB in BF16) and a 16 kHz mono PCM16 WAV.  Run with
    /// `--features parity-trace` and the paths in the environment; see
    /// `tools/oracle/search_asr/README.md`.
    ///
    /// The three environment variables are:
    ///
    /// * `RMI_SEARCH_ASR_MMPROJ` -- the mmproj GGUF;
    /// * `RMI_SEARCH_ASR_WAV` -- the 16 kHz mono PCM16 WAV;
    /// * `RMI_SEARCH_ASR_COMPUTE` -- `cpu`, `auto` or `vulkan`.
    ///
    /// The last one is what makes the device path measurable: the tower
    /// runs on the device, and the test reports how many submissions the
    /// device made.  Under the strict Vulkan policy the count is checked,
    /// so a device path that silently fell back to the host fails here.
    #[cfg(feature = "parity-trace")]
    #[test]
    #[ignore = "requires RMI_SEARCH_ASR_MMPROJ and RMI_SEARCH_ASR_WAV"]
    fn search_asr_audio_tower_trace() {
        use crate::ops::audio::frontend::log_mel_windows_trimmed;

        let policy = match std::env::var("RMI_SEARCH_ASR_COMPUTE").as_deref() {
            Ok("vulkan") => crate::compute::ComputePolicy::Vulkan,
            Ok("auto") => crate::compute::ComputePolicy::Auto,
            Ok("cpu") | Err(_) => crate::compute::ComputePolicy::Cpu,
            _ => panic!("expected cpu, auto or vulkan"),
        };
        let _scope = policy.configure_cli().unwrap();

        if let Ok(trace) = std::env::var("RMI_PARITY_TRACE") {
            let _ = std::fs::remove_file(&trace);
        }
        let mmproj = std::env::var("RMI_SEARCH_ASR_MMPROJ")
            .expect("RMI_SEARCH_ASR_MMPROJ must point at the Search-ASR mmproj GGUF");
        let wav = std::env::var("RMI_SEARCH_ASR_WAV")
            .expect("RMI_SEARCH_ASR_WAV must point at a 16 kHz mono PCM16 WAV");
        let source: Arc<dyn TensorSource> = Arc::from(
            crate::format::ggufrs::open_model_source(
                std::path::Path::new(&mmproj),
                crate::format::ggufrs::ComponentRole::Mmproj,
            )
            .expect("open Search-ASR mmproj"),
        );
        let bytes = std::fs::read(&wav).expect("read Search-ASR parity WAV");
        let samples = decode_pcm16_wav(&bytes).expect("decode Search-ASR parity WAV");
        let windows = log_mel_windows_trimmed(&samples).expect("Search-ASR Mel windows");
        let model = Qwen3AudioModel::from_source(source, Arc::new(ComputePool::new(1)))
            .expect("load Search-ASR audio tower");
        #[cfg(feature = "vulkan")]
        let before = policy
            .context()
            .unwrap()
            .map(|device| (device, device.compute_stats()));
        let started = std::time::Instant::now();
        let embeddings = model
            .encode(&windows)
            .expect("encode Search-ASR audio tower");
        eprintln!("audio compute={policy:?} elapsed={:?}", started.elapsed());
        #[cfg(feature = "vulkan")]
        if let Some((device, initial)) = before {
            let stats = device.compute_stats().since(initial);
            eprintln!("audio device stats {stats:?}");
            if policy == crate::compute::ComputePolicy::Vulkan {
                // Every layer submits its attention and its projections,
                // and the projector submits two more.  A device path that
                // fell back to the host would submit nothing.
                assert!(stats.submissions >= (model.config.layers * 7 + 6) as u64);
            }
        }
        assert!(embeddings.tokens > 0);
        assert_eq!(embeddings.dim, model.config().projection);
        assert_eq!(embeddings.values.len(), embeddings.tokens * embeddings.dim);
        eprintln!(
            "search-asr audio trace: {} samples, {} windows, {} tokens, {} values",
            samples.len(),
            windows.len(),
            embeddings.tokens,
            embeddings.values.len()
        );
    }

    #[derive(Default)]
    struct MapTensorSource {
        metadata: HashMap<String, MetaValue>,
        tensors: HashMap<String, TensorInfo>,
        data: HashMap<String, Vec<u8>>,
    }

    impl TensorSource for MapTensorSource {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            self.metadata.get(key)
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.tensors.get(name)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.data.get(name).map(Vec::as_slice)
        }
    }

    fn add_tensor(
        source: &mut MapTensorSource,
        name: impl Into<String>,
        dims: &[u64],
        ggml_type: GGMLType,
    ) {
        let name = name.into();
        source.tensors.insert(
            name.clone(),
            TensorInfo {
                name,
                dims: dims.to_vec(),
                ggml_type,
                offset: 0,
            },
        );
    }

    fn valid_qwen3a_source() -> MapTensorSource {
        let mut source = MapTensorSource {
            metadata: HashMap::from([
                (
                    "general.architecture".into(),
                    MetaValue::String("clip".into()),
                ),
                ("general.type".into(), MetaValue::String("mmproj".into())),
                ("clip.has_audio_encoder".into(), MetaValue::Bool(true)),
                (
                    "clip.audio.projector_type".into(),
                    MetaValue::String("qwen3a".into()),
                ),
                ("clip.audio.embedding_length".into(), MetaValue::Uint32(896)),
                (
                    "clip.audio.feed_forward_length".into(),
                    MetaValue::Uint32(3584),
                ),
                ("clip.audio.block_count".into(), MetaValue::Uint32(18)),
                (
                    "clip.audio.attention.head_count".into(),
                    MetaValue::Uint32(14),
                ),
                ("clip.audio.num_mel_bins".into(), MetaValue::Uint32(128)),
                ("clip.audio.projection_dim".into(), MetaValue::Uint32(1024)),
                (
                    "clip.audio.attention.layer_norm_epsilon".into(),
                    MetaValue::Float32(1e-5),
                ),
            ]),
            tensors: HashMap::new(),
            data: HashMap::new(),
        };
        for i in 0..18 {
            let prefix = format!("a.blk.{i}");
            for name in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                add_tensor(
                    &mut source,
                    format!("{prefix}.{name}.weight"),
                    &[896, 896],
                    GGMLType::Q8_0,
                );
                add_tensor(
                    &mut source,
                    format!("{prefix}.{name}.bias"),
                    &[896],
                    GGMLType::F32,
                );
            }
            for name in ["ln1", "ln2"] {
                add_tensor(
                    &mut source,
                    format!("{prefix}.{name}.weight"),
                    &[896],
                    GGMLType::F32,
                );
                add_tensor(
                    &mut source,
                    format!("{prefix}.{name}.bias"),
                    &[896],
                    GGMLType::F32,
                );
            }
            add_tensor(
                &mut source,
                format!("{prefix}.ffn_up.weight"),
                &[896, 3584],
                GGMLType::Q8_0,
            );
            add_tensor(
                &mut source,
                format!("{prefix}.ffn_up.bias"),
                &[3584],
                GGMLType::F32,
            );
            add_tensor(
                &mut source,
                format!("{prefix}.ffn_down.weight"),
                &[3584, 896],
                GGMLType::Q8_0,
            );
            add_tensor(
                &mut source,
                format!("{prefix}.ffn_down.bias"),
                &[896],
                GGMLType::F32,
            );
        }
        for (name, dims, ggml_type) in [
            ("a.position_embd.weight", &[896, 1500][..], GGMLType::F32),
            ("a.conv2d.1.weight", &[3, 3, 1, 480][..], GGMLType::F16),
            ("a.conv2d.1.bias", &[1, 1, 480][..], GGMLType::F32),
            ("a.conv2d.2.weight", &[3, 3, 480, 480][..], GGMLType::F16),
            ("a.conv2d.2.bias", &[1, 1, 480][..], GGMLType::F32),
            ("a.conv2d.3.weight", &[3, 3, 480, 480][..], GGMLType::F16),
            ("a.conv2d.3.bias", &[1, 1, 480][..], GGMLType::F32),
            ("a.conv_out.weight", &[7680, 896][..], GGMLType::F16),
            ("a.post_ln.weight", &[896][..], GGMLType::F32),
            ("a.post_ln.bias", &[896][..], GGMLType::F32),
            ("mm.a.mlp.1.weight", &[896, 896][..], GGMLType::Q8_0),
            ("mm.a.mlp.1.bias", &[896][..], GGMLType::F32),
            ("mm.a.mlp.2.weight", &[896, 1024][..], GGMLType::Q8_0),
            ("mm.a.mlp.2.bias", &[1024][..], GGMLType::F32),
        ] {
            add_tensor(&mut source, name, dims, ggml_type);
        }
        source
    }

    fn filled_f16(elements: usize, value: f32) -> Vec<u8> {
        let bytes = half::f16::from_f32(value).to_bits().to_le_bytes();
        (0..elements).flat_map(|_| bytes).collect()
    }

    fn filled_f32(elements: usize, value: f32) -> Vec<u8> {
        (0..elements).flat_map(|_| value.to_le_bytes()).collect()
    }

    #[test]
    fn zero_projection_clears_reused_result_buffer() {
        let weight: &'static [u8] = Box::leak(filled_f16(1, 2.0).into_boxed_slice());
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight,
                GGMLType::F16,
                1,
                1,
            )),
            input: 1,
            output: 1,
            bias: Vec::new(),
        };
        let pool = ComputePool::new(1);
        let mut result = Vec::new();

        linear
            .project_f16_with_pool(&[3.0], 1, &mut result, false, &pool)
            .unwrap();
        assert_eq!(result, [6.0]);
        linear
            .project_f16_with_pool(&[0.0], 1, &mut result, false, &pool)
            .unwrap();

        assert_eq!(result, [0.0]);
    }

    #[test]
    fn project_f16_with_round_activations_quantizes_to_f16() {
        // The kernel API takes `QuantizedTensor<'a>`, so we need a
        // weight buffer that lives at least as long as `linear`. For
        // a 2-byte test fixture the leak is fine; the test process
        // exits and frees everything.
        let weight: &'static [u8] = Box::leak(
            crate::ops::f32_to_f16(1.0)
                .to_le_bytes()
                .to_vec()
                .into_boxed_slice(),
        );
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight,
                GGMLType::F16,
                1,
                1,
            )),
            input: 1,
            output: 1,
            bias: Vec::new(),
        };
        let pool = ComputePool::new(1);
        let mut result = Vec::new();
        // 1.0001 rounds to 1.0 in F16, so the matmul returns
        // 1.0 × 1.0 = 1.0 (bit-exact).
        linear
            .project_f16_with_pool(&[1.0001], 1, &mut result, true, &pool)
            .unwrap();
        assert_eq!(result[0].to_bits(), 1.0f32.to_bits());
    }

    /// Row partitioning must not change the projection, including the
    /// optional activation-rounding path.
    #[test]
    fn project_f16_with_pool_is_bit_identical_across_pool_widths() {
        let weights: Vec<u16> = (0..32)
            .map(|index| crate::ops::f32_to_f16(0.25 + index as f32 * 0.031))
            .collect();
        let weight_bytes: &'static [u8] = Box::leak(
            weights
                .iter()
                .flat_map(|bits| bits.to_le_bytes())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        );
        let linear = AudioLinear {
            weight: Weight::from_quantized(QuantizedTensor::from_bytes(
                weight_bytes,
                GGMLType::F16,
                8,
                4,
            )),
            input: 8,
            output: 4,
            bias: vec![0.125, -0.25, 0.5, -0.75],
        };
        let rows = 5;
        let input: Vec<f32> = (0..rows * 8)
            .map(|index| ((index as f32) * 0.37).sin() * 2.0)
            .collect();
        let single = ComputePool::new(1);
        let multi = ComputePool::new(4);
        for round_activations in [false, true] {
            let mut single_result = Vec::new();
            linear
                .project_f16_with_pool(&input, rows, &mut single_result, round_activations, &single)
                .unwrap();
            let mut multi_result = Vec::new();
            linear
                .project_f16_with_pool(&input, rows, &mut multi_result, round_activations, &multi)
                .unwrap();
            assert_eq!(
                single_result
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                multi_result
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "round_activations={round_activations}"
            );
        }
    }

    /// Conv-only Qwen3-ASR model with deterministic non-zero weights. The
    /// transformer layers are empty because `encode_convolution` only touches
    /// the three conv2d blocks and `conv_out`.
    fn qwen3a_conv_only_model(pool: Arc<ComputePool>) -> Qwen3AudioModel {
        let mut source = valid_qwen3a_source();
        for (name, input, output) in [
            ("a.conv2d.1.weight", 1, 480),
            ("a.conv2d.2.weight", 480, 480),
            ("a.conv2d.3.weight", 480, 480),
        ] {
            source
                .data
                .insert(name.into(), filled_f16(3 * 3 * input * output, 0.001));
        }
        for name in ["a.conv2d.1.bias", "a.conv2d.2.bias", "a.conv2d.3.bias"] {
            source.data.insert(name.into(), filled_f32(480, 0.0));
        }
        source
            .data
            .insert("a.conv_out.weight".into(), filled_f16(7680 * 896, 0.001));
        let source: Arc<dyn TensorSource> = Arc::new(source);
        Qwen3AudioModel {
            config: Qwen3AudioConfig::from_source(source.as_ref()).unwrap(),
            pool,
            conv: [
                load_conv2d(&source, "a.conv2d.1", 1, 480).unwrap(),
                load_conv2d(&source, "a.conv2d.2", 480, 480).unwrap(),
                load_conv2d(&source, "a.conv2d.3", 480, 480).unwrap(),
            ],
            conv_out: AudioLinear::load(
                &source,
                "a.conv_out.weight",
                None,
                7680,
                896,
                GGMLType::F16,
                18,
            )
            .unwrap(),
            source,
            positions: Vec::new(),
            layers: Vec::new(),
            post_ln: LayerNormWeights {
                weight: Vec::new(),
                bias: Vec::new(),
            },
            projector_1: zero_q8_linear(32, 32),
            projector_2: zero_q8_linear(32, 32),
            #[cfg(feature = "vulkan")]
            device: std::sync::Mutex::new(None),
            encoded_window_tokens: std::sync::Mutex::new(Vec::new()),
        }
    }

    #[test]
    fn one_mel_chunk_produces_thirteen_hidden_rows() {
        let model = qwen3a_conv_only_model(Arc::new(ComputePool::new(1)));
        let window = MelWindow {
            values: vec![0.0; 128 * 100],
            frames: 100,
            valid_frames: 100,
        };

        let hidden = model.encode_convolution(&window).unwrap();

        assert_eq!(hidden.tokens, 13);
        assert_eq!(hidden.values.len(), 13 * 896);
        assert!(hidden.values.iter().all(|value| value.is_finite()));
    }

    /// The chunk scheduler must return results in chunk order for every pool
    /// width and propagate a chunk error, independent of completion order.
    /// The conv path itself is row-independent; this pins the part the
    /// migration changed.
    #[test]
    fn chunk_scheduler_preserves_order_and_errors_across_pool_widths() {
        for threads in [1, 2, 4] {
            let pool = ComputePool::new(threads);
            let chunks = 7;
            let ordered = run_chunks_in_pool(&pool, chunks, |chunk| Ok(chunk * 10)).unwrap();
            assert_eq!(
                ordered,
                (0..chunks).map(|chunk| chunk * 10).collect::<Vec<_>>(),
                "threads={threads}"
            );
        }
        let pool = ComputePool::new(2);
        let error = run_chunks_in_pool(&pool, 5, |chunk| {
            if chunk == 3 {
                Err("chunk failure".to_string())
            } else {
                Ok(chunk)
            }
        })
        .unwrap_err();
        assert_eq!(error, "chunk failure");
    }

    #[test]
    fn qwen3a_contract_accepts_only_the_fixed_model() {
        let expected = Qwen3AudioConfig {
            hidden: 896,
            ffn: 3584,
            layers: 18,
            heads: 14,
            mel_bins: 128,
            projection: 1024,
            epsilon: 1e-5,
        };
        assert_eq!(
            Qwen3AudioConfig::from_source(&valid_qwen3a_source()).unwrap(),
            expected
        );
    }

    #[test]
    fn qwen3a_contract_rejects_metadata_shape_and_type_drift() {
        let mut missing_metadata = valid_qwen3a_source();
        missing_metadata
            .metadata
            .remove("clip.audio.embedding_length");
        assert!(validate_qwen3a_source(&missing_metadata)
            .unwrap_err()
            .contains("clip.audio.embedding_length"));

        let mut wrong_projector = valid_qwen3a_source();
        wrong_projector.metadata.insert(
            "clip.audio.projector_type".into(),
            MetaValue::String("other".into()),
        );
        assert!(validate_qwen3a_source(&wrong_projector)
            .unwrap_err()
            .contains("clip.audio.projector_type"));

        let mut missing_tensor = valid_qwen3a_source();
        missing_tensor.tensors.remove("a.blk.0.attn_q.weight");
        assert!(validate_qwen3a_source(&missing_tensor)
            .unwrap_err()
            .contains("a.blk.0.attn_q.weight"));

        let mut wrong_shape = valid_qwen3a_source();
        wrong_shape
            .tensors
            .get_mut("a.conv_out.weight")
            .unwrap()
            .dims = vec![896, 7680];
        assert!(validate_qwen3a_source(&wrong_shape)
            .unwrap_err()
            .contains("a.conv_out.weight"));

        let mut wrong_type = valid_qwen3a_source();
        wrong_type
            .tensors
            .get_mut("a.post_ln.weight")
            .unwrap()
            .ggml_type = GGMLType::F16;
        assert!(validate_qwen3a_source(&wrong_type)
            .unwrap_err()
            .contains("a.post_ln.weight"));

        let mut wrong_projection = valid_qwen3a_source();
        wrong_projection
            .metadata
            .insert("clip.audio.projection_dim".into(), MetaValue::Uint32(512));
        assert!(validate_qwen3a_source(&wrong_projection)
            .unwrap_err()
            .contains("clip.audio.projection_dim"));
    }

    #[test]
    fn qwen3a_contract_accepts_bf16_audio_linears() {
        let mut source = valid_qwen3a_source();
        source
            .tensors
            .get_mut("a.blk.0.attn_q.weight")
            .unwrap()
            .ggml_type = GGMLType::BF16;
        assert!(validate_qwen3a_source(&source).is_ok());
    }
}
