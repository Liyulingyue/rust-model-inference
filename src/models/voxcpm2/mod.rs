//! OpenBMB VoxCPM2 inference. Acoustic patches contain four 64-channel
//! frames. Text, acoustic patches and structural markers share the LM's
//! sequence, but the model has no text generation head.

mod codec;
mod network;
mod text;

use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::{rng::TorchMt19937, tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::audio::frontend::decode_pcm16_wav_any_bounded;
use codec::{AudioVae, DecodeState};
use network::{Input, Network};
use std::sync::Arc;

pub const ARCHITECTURE: &str = "voxcpm2";
pub const SAMPLE_RATE: u32 = 48_000;
pub const REFERENCE_RATE: u32 = 16_000;
const MAX_AUDIO_SECONDS: usize = 30;
// Allow two channels at up to 192 kHz, plus RIFF headers.
pub(crate) const MAX_WAV_BYTES: usize = MAX_AUDIO_SECONDS * 192_000 * 2 * 2 + 4096;
pub(crate) const MAX_TEXT_BYTES: usize = 16_384;
const INPUT_SAMPLES_PER_PATCH: usize = 2_560;
const OUTPUT_SAMPLES_PER_PATCH: usize = 7_680;
const PATCH_SIZE: usize = 4;
const CHANNELS: usize = 64;
const PATCH_VALUES: usize = PATCH_SIZE * CHANNELS;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sampling {
    pub steps: usize,
    pub max_patches: usize,
    pub cfg: f32,
    pub seed: Option<u32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            steps: 10,
            max_patches: 4096,
            cfg: 2.0,
            seed: None,
        }
    }
}

impl Sampling {
    pub fn validate(&self) -> Result<(), String> {
        if !(1..=100).contains(&self.steps) {
            return Err("VoxCPM2 steps must be in 1..=100".into());
        }
        if !(1..=4096).contains(&self.max_patches) {
            return Err("VoxCPM2 max_tokens (audio patches) must be in 1..=4096".into());
        }
        if !self.cfg.is_finite() || !(0.1..=10.0).contains(&self.cfg) {
            return Err("VoxCPM2 cfg_scale must be finite and in 0.1..=10".into());
        }
        Ok(())
    }
}

pub(crate) struct SpeechRequest {
    pub text: String,
    pub instruction: Option<String>,
    pub reference: Vec<f32>,
    pub continuation: Vec<f32>,
    pub transcript: Option<String>,
    pub sampling: Sampling,
}

impl SpeechRequest {
    /// Validate request content independently of the loaded tokenizer and weights.
    pub fn validate_shape(&self) -> Result<(), String> {
        self.sampling.validate()?;
        if self.text.trim().is_empty() || self.text.len() > MAX_TEXT_BYTES {
            return Err(format!(
                "VoxCPM2 input must be nonempty and at most {MAX_TEXT_BYTES} UTF-8 bytes"
            ));
        }
        if self.continuation.is_empty() != self.transcript.is_none() {
            return Err("VoxCPM2 continuation requires both audio and a transcript".into());
        }
        if let Some(transcript) = &self.transcript {
            if transcript.trim().is_empty() || transcript.len() > MAX_TEXT_BYTES {
                return Err("VoxCPM2 continuation transcript is blank or too long".into());
            }
            if self.instruction.is_some() {
                return Err(
                    "VoxCPM2 instruction cannot be combined with a continuation transcript".into(),
                );
            }
        }
        if self.instruction.as_deref().is_some_and(|instruction| {
            let trimmed = instruction.trim();
            trimmed.is_empty() || trimmed.len() > MAX_TEXT_BYTES
        }) {
            return Err("VoxCPM2 instruction is blank or too long".into());
        }
        for samples in [&self.reference, &self.continuation] {
            if samples.len() > MAX_AUDIO_SECONDS * REFERENCE_RATE as usize
                || samples.iter().any(|s| !s.is_finite())
            {
                return Err(format!("VoxCPM2 conditioning audio must be finite and at most {MAX_AUDIO_SECONDS} seconds"));
            }
        }
        Ok(())
    }
}

pub(crate) struct PreparedSpeech {
    tokens: Vec<u32>,
    reference: Vec<f32>,
    continuation: Vec<f32>,
    budget: usize,
    retry_at: usize,
    sampling: Sampling,
}

pub(crate) struct SpeechStats {
    pub patches: usize,
    pub seed: u32,
}

pub(crate) struct Model {
    network: yoke::Yoke<Network<'static>, Arc<dyn TensorSource>>,
    vae: AudioVae,
    tokenizer: text::Text,
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
}

pub fn matches_source(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        == Some(ARCHITECTURE)
}

pub(crate) fn required_metadata<'a>(
    source: &'a dyn TensorSource,
    key: &str,
) -> Result<&'a str, String> {
    source
        .metadata(key)
        .and_then(|v| v.to_string_val())
        .ok_or_else(|| format!("Missing string metadata: {key}"))
}

impl Model {
    pub fn load(
        source: Arc<dyn TensorSource>,
        threads: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if !matches_source(source.as_ref()) {
            return Err("Expected a GGUF with architecture voxcpm2".into());
        }
        required_metadata(source.as_ref(), "voxcpm2.config.json")?;
        let tokenizer_json = required_metadata(source.as_ref(), "voxcpm2.tokenizer.json")?;
        let tokenizer_config = required_metadata(source.as_ref(), "voxcpm2.tokenizer_config.json")?;
        if !matches!(
            source.metadata("voxcpm2.converter_version"),
            Some(crate::core::tensor::MetaValue::Uint32(1))
        ) {
            return Err("VoxCPM2 requires voxcpm2.converter_version=1".into());
        }
        let network: yoke::Yoke<Network<'static>, Arc<dyn TensorSource>> =
            yoke::Yoke::try_attach_to_cart(Arc::clone(&source), |source| {
                Network::load(source, required_metadata(source, "voxcpm2.config.json")?)
            })?;
        let tokenizer =
            text::Text::load(tokenizer_json, tokenizer_config, network.get().vocab_size())?;
        let pool = Arc::new(ComputePool::new(threads.max(1)));
        // Validate the requested device/weight bindings before a WAV or HTTP
        // response can start, including an explicit strict-device failure.
        policy.check_build()?;
        if policy == ComputePolicy::Vulkan {
            if crate::ops::scalar_mode() {
                return Err("VoxCPM2 Vulkan mode is unavailable in scalar mode".into());
            }
            let session = network.get().session(policy, Arc::clone(&pool))?;
            if !session.uses_vulkan() {
                return Err("VoxCPM2 requires a usable Vulkan linear executor".into());
            }
        }
        let vae = AudioVae::load(source.as_ref())?;
        Ok(Self {
            network,
            vae,
            tokenizer,
            pool,
            policy,
        })
    }

    pub fn prepare(&self, request: SpeechRequest) -> Result<PreparedSpeech, String> {
        request.validate_shape()?;
        let SpeechRequest {
            text,
            instruction,
            reference,
            continuation,
            transcript,
            sampling,
        } = request;
        let text = if let Some(instruction) = instruction {
            let instruction = instruction.trim();
            text::normalize(&format!("({instruction}){text}"))
        } else {
            text::normalize(&text)
        };
        let target_tokens = self.tokenizer.encode(&text)?;
        let mut tokens = if let Some(transcript) = transcript {
            // Tokenize the literal concatenation once so a BPE merge can
            // span the boundary between prompt and target text.
            self.tokenizer.encode(&(transcript + &text))?
        } else {
            target_tokens.clone()
        };
        if target_tokens.is_empty() {
            return Err("VoxCPM2 input produced no text tokens".into());
        }
        if target_tokens
            .iter()
            .chain(&tokens)
            .any(|&id| id as usize >= self.network.get().vocab_size())
        {
            return Err("VoxCPM2 input contains a tokenizer-only audio prompt alias".into());
        }
        tokens.push(text::AUDIO_START);
        let retry_at = target_tokens.len() * 6;
        let budget = sampling.max_patches.min(retry_at + 10);
        let prefix_len = tokens.len()
            + reference.len().div_ceil(INPUT_SAMPLES_PER_PATCH)
            + 2 * usize::from(!reference.is_empty())
            + continuation.len().div_ceil(INPUT_SAMPLES_PER_PATCH);
        if prefix_len + budget - 1 > self.network.get().context_len() {
            return Err("VoxCPM2 speech request plus output budget exceeds the LM context".into());
        }
        Ok(PreparedSpeech {
            tokens,
            reference,
            continuation,
            budget,
            retry_at,
            sampling,
        })
    }

    pub fn synthesize(
        &self,
        request: &PreparedSpeech,
        cancelled: impl Fn() -> bool,
    ) -> Result<(Vec<f32>, SpeechStats), String> {
        let mut latents = Vec::new();
        let mut context_patches = 0;
        // Match the public generator's bad-case guard. Only buffered audio
        // can be discarded. Streaming commits to its first seed immediately.
        let mut seed = request.sampling.seed.unwrap_or_else(rand::random);
        let mut attempts = 0;
        let stats = loop {
            attempts += 1;
            latents.clear();
            let stats = self.generate(request, seed, &cancelled, |context, patch| {
                if latents.is_empty() {
                    context_patches = context.len();
                    for &p in context.iter().rev() {
                        latents.extend_from_slice(p);
                    }
                }
                latents.extend_from_slice(patch);
                Ok(true)
            })?;
            if cancelled() {
                return Ok((Vec::new(), stats));
            }
            if attempts == 3 || stats.patches < request.retry_at {
                break stats;
            }
            seed = seed.wrapping_add(1);
        };
        let mut samples = self.vae.decode(&self.pool, &latents)?;
        samples.drain(..context_patches * OUTPUT_SAMPLES_PER_PATCH);
        trace("voxcpm2.waveform", None, &[samples.len()], &samples);
        Ok((samples, stats))
    }

    pub fn stream(
        &self,
        request: &PreparedSpeech,
        cancelled: impl Fn() -> bool,
        emit: impl FnMut(&[f32]) -> bool,
    ) -> Result<SpeechStats, String> {
        // The official streaming decoder starts cold, including in continuation mode.
        let mut decoder = DecodeState::default();
        let mut emit = emit;
        let seed = request.sampling.seed.unwrap_or_else(rand::random);
        self.generate(request, seed, &cancelled, |_, patch| {
            let samples = self.vae.decode_chunk(&self.pool, patch, &mut decoder)?;
            Ok(emit(&samples))
        })
    }

    fn generate(
        &self,
        request: &PreparedSpeech,
        seed: u32,
        cancelled: impl Fn() -> bool,
        mut emit_patch: impl FnMut(&[&[f32]], &[f32]) -> Result<bool, String>,
    ) -> Result<SpeechStats, String> {
        let mut stats = SpeechStats { patches: 0, seed };
        if cancelled() {
            return Ok(stats);
        }
        let reference = self.encode_audio(&request.reference, false)?;
        if cancelled() {
            return Ok(stats);
        }
        let continuation = self.encode_audio(&request.continuation, true)?;
        if cancelled() {
            return Ok(stats);
        }
        let sequence = prefix(&request.tokens, &reference, &continuation);
        trace_prefix(&sequence);
        let mut session = self
            .network
            .get()
            .session(self.policy, Arc::clone(&self.pool))?;
        self.policy.trace(
            "voxcpm2.projections",
            if session.uses_vulkan() {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            sequence.len(),
        );
        session.prefill(&sequence)?;
        trace_hidden(None, session.hidden());
        // Newest first, including isolated reference patches if fewer than
        // three patches follow the text. The buffered caller reverses them.
        let history: Vec<_> = if continuation.is_empty() {
            Vec::new()
        } else {
            reference
                .chunks_exact(PATCH_VALUES)
                .chain(continuation.chunks_exact(PATCH_VALUES))
                .rev()
                .take(3)
                .collect()
        };
        let mut rng = TorchMt19937::new(u64::from(seed));
        let mut cond = continuation
            .last_chunk::<PATCH_VALUES>()
            .copied()
            .unwrap_or([0.; PATCH_VALUES])
            .to_vec();
        for index in 0..request.budget {
            if cancelled() {
                break;
            }
            let noise = draw_patch(&mut rng);
            trace(
                "voxcpm2.noise",
                Some(index),
                &[PATCH_SIZE, CHANNELS],
                &noise,
            );
            let patch =
                session.diffuse(&noise, &cond, request.sampling.steps, request.sampling.cfg)?;
            trace(
                "voxcpm2.latent",
                Some(index),
                &[PATCH_SIZE, CHANNELS],
                &patch,
            );
            stats.patches += 1;
            if !emit_patch(&history, &patch)? || cancelled() {
                break;
            }
            let stop = session.stop_logits()?;
            trace("voxcpm2.stop", Some(index), &[2], &stop);
            // The reference tests the old semantic state after emitting the
            // patch. An exact tie selects class zero (continue).
            if (index > 2 && stop[1] > stop[0]) || index + 1 == request.budget {
                break;
            }
            session.advance(&patch)?;
            trace_hidden(Some(index), session.hidden());
            cond = patch;
        }
        Ok(stats)
    }

    fn encode_audio(&self, samples: &[f32], left: bool) -> Result<Vec<f32>, String> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }
        let padded_len = samples.len().next_multiple_of(INPUT_SAMPLES_PER_PATCH);
        let mut padded = vec![0.0; padded_len];
        let offset = if left { padded_len - samples.len() } else { 0 };
        padded[offset..offset + samples.len()].copy_from_slice(samples);
        self.vae.encode(&self.pool, &padded)
    }
}

fn prefix<'a>(tokens: &[u32], reference: &'a [f32], continuation: &'a [f32]) -> Vec<Input<'a>> {
    let mut sequence = Vec::new();
    if !reference.is_empty() {
        sequence.push(Input::Token(text::REF_START));
        sequence.extend(reference.chunks_exact(PATCH_VALUES).map(Input::Patch));
        sequence.push(Input::Token(text::REF_END));
    }
    sequence.extend(tokens.iter().copied().map(Input::Token));
    sequence.extend(continuation.chunks_exact(PATCH_VALUES).map(Input::Patch));
    sequence
}

fn draw_patch(rng: &mut TorchMt19937) -> [f32; PATCH_VALUES] {
    let mut channel_major = [0.; PATCH_VALUES];
    rng.fill_normal_torch_cpu(&mut channel_major);
    std::array::from_fn(|i| channel_major[(i % CHANNELS) * PATCH_SIZE + i / CHANNELS])
}

pub(crate) fn audio_from_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err("VoxCPM2 conditioning WAV exceeds the byte limit".into());
    }
    let audio = decode_pcm16_wav_any_bounded(bytes, MAX_AUDIO_SECONDS * 192_000 * 2)
        .map_err(|e| format!("Invalid VoxCPM2 conditioning PCM16 WAV: {e:?}"))?;
    if audio.channels > 2
        || ![
            8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400,
            192_000,
        ]
        .contains(&audio.sample_rate)
    {
        return Err("VoxCPM2 conditioning WAV requires mono or stereo and a standard rate from 8 to 192 kHz".into());
    }
    let channels = usize::from(audio.channels);
    if audio.samples.len() / channels > MAX_AUDIO_SECONDS * audio.sample_rate as usize {
        return Err(format!(
            "VoxCPM2 conditioning WAV must be at most {MAX_AUDIO_SECONDS} seconds"
        ));
    }
    let mono = if channels == 1 {
        audio.samples
    } else {
        audio
            .samples
            .chunks_exact(channels)
            .map(|frame| 0.5 * (frame[0] + frame[1]))
            .collect()
    };
    Ok(if audio.sample_rate == REFERENCE_RATE {
        mono
    } else {
        crate::models::dots::speaker::Resampler::new(audio.sample_rate, REFERENCE_RATE)
            .resample(&mono)
    })
}

fn trace(name: &str, step: Option<usize>, shape: &[usize], values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::report(crate::parity_trace::checkpoint_at(
            name, None, step, shape, values,
        ));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, step, shape, values);
}

fn trace_hidden(step: Option<usize>, (base, residual): (&[f32], &[f32])) {
    trace("voxcpm2.semantic", step, &[base.len()], base);
    trace("voxcpm2.residual", step, &[residual.len()], residual);
}

fn trace_prefix(sequence: &[Input<'_>]) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled("voxcpm2.prefix") {
        let ids: Vec<_> = sequence
            .iter()
            .map(|item| match item {
                Input::Token(id) => *id as f32,
                Input::Patch(_) => -1.0,
            })
            .collect();
        trace("voxcpm2.prefix", None, &[ids.len()], &ids);
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = sequence;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combined_prefix_isolates_reference_and_appends_continuation() {
        let reference = vec![1.; 2 * PATCH_VALUES];
        let continuation = vec![2.; PATCH_VALUES];
        let tokens = [123, text::AUDIO_START];
        let p = prefix(&tokens, &reference, &continuation);
        assert_eq!(p.len(), 7);
        assert!(matches!(p[0], Input::Token(103)));
        assert!(matches!(p[1], Input::Patch(x) if x == &reference[..PATCH_VALUES]));
        assert!(matches!(p[2], Input::Patch(x) if x == &reference[PATCH_VALUES..]));
        assert!(matches!(
            p[3..6],
            [Input::Token(104), Input::Token(123), Input::Token(101)]
        ));
        assert!(matches!(p[6], Input::Patch(x) if x == continuation));
    }

    #[test]
    fn sampling_rejects_nonfinite_cfg_and_empty_step_budgets() {
        assert!(Sampling {
            cfg: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(Sampling {
            steps: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(Sampling {
            max_patches: 0,
            ..Default::default()
        }
        .validate()
        .is_err());
        let default = Sampling::default();
        assert!(default.validate().is_ok());
        assert_eq!((default.steps, default.max_patches), (10, 4096));
        assert_eq!(default.cfg, 2.0);
        assert!(default.seed.is_none());
    }

    #[test]
    fn conditioning_wav_mixes_channels_and_resamples_to_complete_frames() {
        let wav = |samples: &[f32], rate, channels| {
            crate::format::wav::encode_wav_pcm16_channels(samples, rate, channels).unwrap()
        };
        let mono = audio_from_wav(&wav(&[0.5, -0.5, 0.25, 0.25], 16000, 2)).unwrap();
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 1e-6 && (mono[1] - 0.25).abs() < 1e-4);
        assert_eq!(
            audio_from_wav(&wav(&[0.2; 481], 48000, 1)).unwrap().len(),
            161
        );
        assert_eq!(
            audio_from_wav(&wav(&[0.2; 80], 8000, 1)).unwrap().len(),
            160
        );
        assert!(audio_from_wav(&wav(&[0.1; 3], 16000, 3)).is_err());
        assert!(audio_from_wav(&wav(&[0.1; 2], 12345, 1)).is_err());
        assert!(audio_from_wav(b"RIFF").is_err());
    }

    #[test]
    fn target_whitespace_matches_the_official_pipeline_without_trimming() {
        assert_eq!(
            text::normalize("   café\t\n你好\u{a0}\u{202f}界   "),
            " café 你好 界 "
        );
    }
}
