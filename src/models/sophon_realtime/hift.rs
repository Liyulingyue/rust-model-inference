//! Causal 24 kHz HiFT vocoder with explicit excitation noise for numerical comparisons.

use super::execution::Execution;
use super::flow::{load_f32, Conv};
use crate::core::tensor::{require_tensor_type, GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::audio::frontend::RealFft;
use crate::ops::kernel::Weight;
use crate::ops::nn::Linear;

const MEL: usize = 80;
const HARMONICS: usize = 9;
const EXCITATION_PER_FRAME: usize = SAMPLES_PER_FRAME * HARMONICS;
pub const SAMPLE_RATE: usize = 24_000;
pub const SAMPLES_PER_FRAME: usize = 480;

pub struct HiFT<'a> {
    execution: Execution,
    f0: Vec<Conv>,
    classifier: Linear<'a>,
    source: Linear<'a>,
    pre: Conv,
    up: Vec<Conv>,
    down: Vec<Conv>,
    source_blocks: Vec<ResBlock>,
    blocks: Vec<ResBlock>,
    post: Conv,
}

#[derive(Default)]
pub struct HiFTStream {
    mel: Vec<f32>,
    frames: usize,
    first_frame: usize,
    emitted_samples: usize,
    source: Vec<f32>,
    phase: [f64; HARMONICS],
}

impl HiFTStream {
    pub fn push_until(
        &mut self,
        hift: &HiFT<'_>,
        prefix: &[f32],
        finalize: bool,
        noise: &[f32],
        pool: &ComputePool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        // The causal vocoder stack and centered STFT reach fewer than 64 mel frames back.
        const LOOKBACK: usize = 64;
        // Four causal pitch convolutions each retain two frames to the left.
        const PITCH_LOOKBACK: usize = 8;

        super::check_cancelled(cancelled)?;
        let frames = prefix.len() / MEL;
        validate_mel(prefix, frames, finalize)?;
        if frames < self.frames {
            return Err("streamed mel prefix became shorter".into());
        }
        let source_end = self.first_frame + self.source.len() / SAMPLES_PER_FRAME;
        let pitch_frames = frames - if finalize { 0 } else { 3 };
        if pitch_frames == source_end {
            return Ok(Vec::new());
        }
        let noise = noise
            .get(source_end * EXCITATION_PER_FRAME..pitch_frames * EXCITATION_PER_FRAME)
            .ok_or("speech exceeds the excitation budget")?;
        let window = frames - self.first_frame;
        let mel = self.append_mel(prefix, frames);
        let pitch_start = source_end.saturating_sub(PITCH_LOOKBACK);
        let pitch_input = crop_channels(&mel, MEL, window, pitch_start - self.first_frame..window);
        let pitch = hift.predict_f0(&pitch_input, frames - pitch_start, finalize, pool)?;
        super::check_cancelled(cancelled)?;
        let mut phase = self.phase;
        let mut source = self.source.clone();
        source.extend(hift.project_source(
            &pitch[source_end - pitch_start..],
            noise,
            &mut phase,
            pool,
        )?);

        let decode_frames = pitch_frames - self.first_frame;
        let input = crop_channels(&mel, MEL, window, 0..decode_frames);
        let mut waveform =
            hift.decode_until(&input, decode_frames, &source, finalize, pool, cancelled)?;
        super::check_cancelled(cancelled)?;
        let skip = self.emitted_samples - self.first_frame * SAMPLES_PER_FRAME;
        if skip > waveform.len() {
            return Err("streamed speech prefix became shorter".into());
        }
        waveform.drain(..skip);

        self.emitted_samples += waveform.len();
        let start = (self.emitted_samples / SAMPLES_PER_FRAME).saturating_sub(LOOKBACK);
        let discard = start - self.first_frame;
        self.mel = crop_channels(&mel, MEL, window, discard..window);
        source.drain(..discard * SAMPLES_PER_FRAME);
        self.source = source;
        self.phase = phase;
        self.first_frame = start;
        self.frames = frames;
        Ok(waveform)
    }

    fn append_mel(&self, prefix: &[f32], frames: usize) -> Vec<f32> {
        let retained = self.frames - self.first_frame;
        let mut mel = Vec::with_capacity(MEL * (frames - self.first_frame));
        for (channel, row) in prefix.chunks_exact(frames).enumerate() {
            mel.extend_from_slice(&self.mel[channel * retained..(channel + 1) * retained]);
            mel.extend_from_slice(&row[self.frames..]);
        }
        mel
    }
}

impl<'a> HiFT<'a> {
    pub fn load_with_compute(
        source: &'a dyn TensorSource,
        compute: crate::compute::ComputePolicy,
    ) -> Result<Self, String> {
        let mut model = Self::load(source)?;
        model.execution = Execution::new(compute)?;
        Ok(model)
    }

    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        super::require_string(source, "general.architecture", "sophon_realtime_hift")?;
        super::require_string(source, "sophon_realtime.component", "hift")?;
        super::require_string(
            source,
            "sophon_realtime.source_revision",
            super::SOURCE_REVISION,
        )?;
        let config: serde_json::Value = serde_json::from_str(
            source
                .metadata("sophon_realtime.hift_config_json")
                .and_then(MetaValue::to_string_val)
                .ok_or("missing HiFT config")?,
        )
        .map_err(|e| format!("invalid HiFT config: {e}"))?;
        let expected = serde_json::json!({
            "in_channels":80,"base_channels":512,"nb_harmonics":8,"sampling_rate":24000,
            "nsf_alpha":0.1,"nsf_sigma":0.003,"nsf_voiced_threshold":10,
            "upsample_rates":[8,5,3],"upsample_kernel_sizes":[16,11,7],
            "istft_n_fft":16,"istft_hop_len":4,"resblock_kernel_sizes":[3,7,11],
            "resblock_dilation_sizes":[[1,3,5],[1,3,5],[1,3,5]],
            "source_resblock_kernel_sizes":[7,7,11],
            "source_resblock_dilation_sizes":[[1,3,5],[1,3,5],[1,3,5]],
            "lrelu_slope":0.1,"final_lrelu_slope":0.01,"audio_limit":0.99,
            "conv_pre_look_right":4,"f0_cond_channels":512,"f0_num_class":1,
            "snake_alpha_logscale":false,"snake_epsilon":1e-9,
            "upsample_mode":"nearest_then_causal_conv1d","conv_layout":"OIK",
            "stft_center":true,"stft_pad_mode":"reflect","stft_periodic_hann":true
        });
        if config != expected {
            return Err("unsupported HiFT configuration".into());
        }
        Self::from_tensors(source)
    }

    /// MiniCPM-o 5.5 ships the same causal HiFT with a different metadata tag.
    pub fn load_causal_hift(source: &'a dyn TensorSource) -> Result<Self, String> {
        super::require_string(source, "general.architecture", "causal_hift")?;
        for (key, value) in [
            ("nsf_alpha", 0.1f32),
            ("nsf_sigma", 0.003),
            ("nsf_voiced_threshold", 10.0),
            ("lrelu_slope", 0.1),
            ("audio_limit", 0.99),
        ] {
            let got = source
                .metadata(&format!("causal_hift.{key}"))
                .and_then(MetaValue::to_f64)
                .map(|v| v as f32);
            if got != Some(value) {
                return Err(format!("unsupported causal HiFT {key}"));
            }
        }
        Self::from_tensors(source)
    }

    pub fn load_causal_hift_with_compute(
        source: &'a dyn TensorSource,
        compute: crate::compute::ComputePolicy,
    ) -> Result<Self, String> {
        let mut model = Self::load_causal_hift(source)?;
        model.execution = Execution::new(compute)?;
        Ok(model)
    }

    fn from_tensors(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut up = Vec::new();
        let mut down = Vec::new();
        let mut source_blocks = Vec::new();
        let mut blocks = Vec::new();
        for stage in 0..3 {
            let channels = 256 >> stage;
            up.push(Conv::load(
                source,
                &format!("ups.{stage}"),
                channels * 2,
                channels,
                [16, 11, 7][stage],
                1,
            )?);
            let stride = [15, 3, 1][stage];
            down.push(Conv::load(
                source,
                &format!("source_downs.{stage}"),
                18,
                channels,
                if stride == 1 { 1 } else { stride * 2 },
                1,
            )?);
            source_blocks.push(ResBlock::load(
                source,
                &format!("source_resblocks.{stage}"),
                channels,
                [7, 7, 11][stage],
            )?);
            for (index, kernel) in [3, 7, 11].into_iter().enumerate() {
                blocks.push(ResBlock::load(
                    source,
                    &format!("resblocks.{}", stage * 3 + index),
                    channels,
                    kernel,
                )?);
            }
        }
        Ok(Self {
            execution: Execution::cpu(),
            f0: (0..5)
                .map(|i| {
                    Conv::load(
                        source,
                        &format!("f0_predictor.condnet.{}", i * 2),
                        if i == 0 { MEL } else { 512 },
                        512,
                        if i == 0 { 4 } else { 3 },
                        1,
                    )
                })
                .collect::<Result<_, _>>()?,
            classifier: linear(source, "f0_predictor.classifier", 512, 1)?,
            source: linear(source, "m_source.l_linear", HARMONICS, 1)?,
            pre: Conv::load(source, "conv_pre", MEL, 512, 5, 1)?,
            up,
            down,
            source_blocks,
            blocks,
            post: Conv::load(source, "conv_post", 64, 18, 7, 1)?,
        })
    }

    pub fn predict_f0(
        &self,
        mel: &[f32],
        frames: usize,
        finalize: bool,
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        validate_mel(mel, frames, finalize)?;
        // The released inference computes pitch in F64 and casts back to the mel dtype.
        let mel: Vec<_> = mel.iter().map(|&value| f64::from(value)).collect();
        let (mut hidden, rows) =
            self.f0[0].forward_f64(&mel, frames, 0, if finalize { 3 } else { 0 }, pool)?;
        elu(&mut hidden);
        for layer in &self.f0[1..] {
            hidden = layer.forward_f64(&hidden, rows, 2, 0, pool)?.0;
            elu(&mut hidden);
        }
        let weights = self
            .classifier
            .f32_weight()
            .ok_or("missing HiFT pitch weights")?;
        let bias = self.classifier.bias().ok_or("missing HiFT pitch bias")?;
        let mut pitch = vec![0.0; rows];
        for (signal, &weight) in hidden.chunks_exact(rows).zip(weights) {
            let weight = f64::from(weight);
            for (pitch, &value) in pitch.iter_mut().zip(signal) {
                *pitch += weight * value;
            }
        }
        let bias = f64::from(bias[0]);
        let f0: Vec<_> = pitch
            .iter()
            .map(|&value| (value + bias).abs() as f32)
            .collect();
        finite("f0", &f0)?;
        trace("f0", &[rows], &f0);
        Ok(f0)
    }

    /// `noise` is [frames * 480, 9] uniform excitation, corresponding to the
    /// reference's nonpersistent causal sine_waves buffer rather than a model weight.
    pub fn synthesize(
        &self,
        mel: &[f32],
        frames: usize,
        finalize: bool,
        noise: &[f32],
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        self.synthesize_until(mel, frames, finalize, noise, pool, &|| false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn synthesize_until(
        &self,
        mel: &[f32],
        frames: usize,
        finalize: bool,
        noise: &[f32],
        pool: &ComputePool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        super::check_cancelled(cancelled)?;
        let f0 = self.predict_f0(mel, frames, finalize, pool)?;
        super::check_cancelled(cancelled)?;
        let source = self.project_source(&f0, noise, &mut [0.; HARMONICS], pool)?;
        let cropped = crop_channels(mel, MEL, frames, 0..f0.len());
        self.decode_until(&cropped, f0.len(), &source, finalize, pool, cancelled)
    }

    fn project_source(
        &self,
        f0: &[f32],
        noise: &[f32],
        phase: &mut [f64; HARMONICS],
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        let expected = f0.len() * EXCITATION_PER_FRAME;
        if noise.len() != expected || noise.iter().any(|n| !n.is_finite()) {
            return Err(format!(
                "HiFT excitation must contain {expected} finite values"
            ));
        }
        let harmonics = excitation(f0, noise, phase)?;
        let mut source =
            self.execution
                .linear(&self.source, pool, &harmonics, f0.len() * SAMPLES_PER_FRAME)?;
        source.iter_mut().for_each(|x| *x = x.tanh());
        trace("source", &[source.len()], &source);
        Ok(source)
    }

    pub fn decode(
        &self,
        mel: &[f32],
        frames: usize,
        source: &[f32],
        finalize: bool,
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        self.decode_until(mel, frames, source, finalize, pool, &|| false)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_until(
        &self,
        mel: &[f32],
        frames: usize,
        source: &[f32],
        finalize: bool,
        pool: &ComputePool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        super::check_cancelled(cancelled)?;
        if frames == 0
            || mel.len() != MEL * frames
            || source.len() != frames * SAMPLES_PER_FRAME
            || (!finalize && frames <= 5)
        {
            return Err("invalid HiFT mel/excitation dimensions".into());
        }
        finite("mel", mel)?;
        finite("source", source)?;
        let (mut spectrum, mut source_frames) =
            source_spectrum_with_compute(source, &self.execution)?;
        let (mut hidden, mut rows) = self.pre.forward(
            mel,
            frames,
            0,
            if finalize { 4 } else { 0 },
            1,
            1,
            pool,
            &self.execution,
        )?;
        if !finalize {
            let keep = source_frames
                .checked_sub(480)
                .ok_or("HiFT source too short")?;
            spectrum = crop_channels(&spectrum, 18, source_frames, 0..keep);
            source_frames = keep;
        }
        for stage in 0..3 {
            super::check_cancelled(cancelled)?;
            leaky(&mut hidden, 0.1);
            let rate = [8, 5, 3][stage];
            hidden = nearest(&hidden, 512 >> stage, rows, rate)?;
            rows *= rate;
            (hidden, rows) = self.up[stage].forward(
                &hidden,
                rows,
                [15, 10, 6][stage],
                0,
                1,
                1,
                pool,
                &self.execution,
            )?;
            if stage == 2 {
                hidden = reflect_left_one(&hidden, 64, rows)?;
                rows += 1;
            }
            let stride = [15, 3, 1][stage];
            let (conditioning, conditioning_rows) = self.down[stage].forward(
                &spectrum,
                source_frames,
                stride - 1,
                0,
                stride,
                1,
                pool,
                &self.execution,
            )?;
            if rows != conditioning_rows {
                return Err("HiFT source/mel frame mismatch".into());
            }
            let conditioning =
                self.source_blocks[stage].forward(conditioning, rows, pool, &self.execution)?;
            add(&mut hidden, &conditioning)?;
            let mut sum = vec![0.0; hidden.len()];
            for block in &self.blocks[stage * 3..stage * 3 + 3] {
                super::check_cancelled(cancelled)?;
                add(
                    &mut sum,
                    &block.forward(hidden.clone(), rows, pool, &self.execution)?,
                )?;
            }
            sum.iter_mut().for_each(|x| *x /= 3.0);
            hidden = sum;
            trace(&format!("stage.{stage}"), &[256 >> stage, rows], &hidden);
        }
        leaky(&mut hidden, 0.01);
        let (spectral, spectral_frames) =
            self.post
                .forward(&hidden, rows, 6, 0, 1, 1, pool, &self.execution)?;
        trace("spectrum", &[18, spectral_frames], &spectral);
        let mut waveform = waveform_with_compute(&spectral, spectral_frames, &self.execution)?;
        if !finalize {
            waveform.truncate(
                waveform
                    .len()
                    .checked_sub(480)
                    .ok_or("HiFT nonfinal waveform too short")?,
            );
        }
        waveform.iter_mut().for_each(|x| *x = x.clamp(-0.99, 0.99));
        finite("waveform", &waveform)?;
        trace("waveform", &[waveform.len()], &waveform);
        Ok(waveform)
    }
}

struct ResBlock {
    channels: usize,
    kernel: usize,
    first: Vec<(Conv, Vec<f32>)>,
    second: Vec<(Conv, Vec<f32>)>,
}

impl ResBlock {
    fn load(
        source: &dyn TensorSource,
        name: &str,
        channels: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        let branch = |index| {
            (0..3)
                .map(|i| {
                    Ok((
                        Conv::load(
                            source,
                            &format!("{name}.convs{index}.{i}"),
                            channels,
                            channels,
                            kernel,
                            1,
                        )?,
                        load_f32(
                            source,
                            &format!("{name}.activations{index}.{i}.alpha"),
                            &[channels as u64],
                        )?,
                    ))
                })
                .collect::<Result<Vec<_>, String>>()
        };
        Ok(Self {
            channels,
            kernel,
            first: branch(1)?,
            second: branch(2)?,
        })
    }
    fn forward(
        &self,
        mut input: Vec<f32>,
        frames: usize,
        pool: &ComputePool,
        execution: &Execution,
    ) -> Result<Vec<f32>, String> {
        if input.len() != self.channels * frames {
            return Err("invalid HiFT residual input".into());
        }
        for (i, dilation) in [1, 3, 5].into_iter().enumerate() {
            let mut x = input.clone();
            snake(&mut x, frames, &self.first[i].1)?;
            let (mut x, _) = self.first[i].0.forward(
                &x,
                frames,
                (self.kernel - 1) * dilation,
                0,
                1,
                dilation,
                pool,
                execution,
            )?;
            snake(&mut x, frames, &self.second[i].1)?;
            let (x, _) =
                self.second[i]
                    .0
                    .forward(&x, frames, self.kernel - 1, 0, 1, 1, pool, execution)?;
            add(&mut input, &x)?;
        }
        Ok(input)
    }
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Linear<'a>, String> {
    let key = format!("{name}.weight");
    require_tensor_type(
        source,
        &key,
        &[input as u64, output as u64],
        &[GGMLType::F32],
    )?;
    let weight = Weight::from_f32_bytes(
        source
            .tensor_slice(&key)
            .ok_or_else(|| format!("missing {key}"))?,
        input,
        output,
    )
    .ok_or("invalid HiFT matrix")?;
    Linear::from_weight(
        weight,
        Some(load_f32(source, &format!("{name}.bias"), &[output as u64])?),
    )
}

fn validate_mel(mel: &[f32], frames: usize, finalize: bool) -> Result<(), String> {
    if frames == 0 || frames > 15000 || mel.len() != frames * MEL || (!finalize && frames <= 8) {
        return Err(
            "HiFT requires 1..=15000 mel frames, or at least 9 for a nonfinal chunk".into(),
        );
    }
    finite("mel", mel)
}
fn finite(name: &str, values: &[f32]) -> Result<(), String> {
    if values.iter().any(|x| !x.is_finite()) {
        Err(format!("nonfinite HiFT {name}"))
    } else {
        Ok(())
    }
}
fn elu(values: &mut [f64]) {
    for x in values {
        if *x < 0.0 {
            *x = x.exp_m1();
        }
    }
}
pub(crate) fn leaky(values: &mut [f32], slope: f32) {
    for x in values {
        if *x < 0.0 {
            *x *= slope;
        }
    }
}
fn add(left: &mut [f32], right: &[f32]) -> Result<(), String> {
    if left.len() != right.len() {
        return Err("HiFT residual shape mismatch".into());
    }
    crate::ops::vec_add_into(right, left);
    Ok(())
}
pub(crate) fn snake(values: &mut [f32], frames: usize, alpha: &[f32]) -> Result<(), String> {
    if frames == 0 || values.len() != frames * alpha.len() {
        return Err("invalid Snake dimensions".into());
    }
    for (channel, &a) in values.chunks_exact_mut(frames).zip(alpha) {
        for value in channel {
            *value += (*value * a).sin().powi(2) / (a + 1e-9);
        }
    }
    finite("Snake", values)
}
fn crop_channels(
    input: &[f32],
    channels: usize,
    frames: usize,
    keep: std::ops::Range<usize>,
) -> Vec<f32> {
    debug_assert!(keep.end <= frames && input.len() == channels * frames);
    input
        .chunks_exact(frames)
        .flat_map(|row| row[keep.clone()].iter().copied())
        .collect()
}
fn nearest(
    input: &[f32],
    channels: usize,
    frames: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    if input.len() != channels * frames || scale == 0 {
        return Err("invalid HiFT upsample".into());
    }
    Ok(input
        .iter()
        .flat_map(|&v| std::iter::repeat_n(v, scale))
        .collect())
}
pub(crate) fn reflect_left_one(
    input: &[f32],
    channels: usize,
    frames: usize,
) -> Result<Vec<f32>, String> {
    if frames < 2 || input.len() != channels * frames {
        return Err("HiFT reflection requires at least 2 frames".into());
    }
    Ok(input
        .chunks_exact(frames)
        .flat_map(|row| std::iter::once(row[1]).chain(row.iter().copied()))
        .collect())
}

fn excitation(f0: &[f32], noise: &[f32], phase: &mut [f64; HARMONICS]) -> Result<Vec<f32>, String> {
    if noise.len() != f0.len() * EXCITATION_PER_FRAME {
        return Err("invalid excitation length".into());
    }
    let mut output = vec![0.0; noise.len()];
    for (frame, &frequency) in f0.iter().enumerate() {
        let voiced = frequency > 10.0;
        let amplitude = if voiced { 0.003 } else { 0.1 / 3.0 };
        let mut sine = [0.0; HARMONICS];
        // Linear downsampling selects the centre of each constant 480-sample F0 frame.
        for h in 0..HARMONICS {
            let increment = (frequency * (h + 1) as f32 / SAMPLE_RATE as f32).rem_euclid(1.0);
            phase[h] += f64::from(increment);
            sine[h] = if voiced {
                ((phase[h] as f32 * (2.0 * std::f32::consts::PI)) * SAMPLES_PER_FRAME as f32).sin()
                    * 0.1
            } else {
                0.0
            };
        }
        for sample in frame * SAMPLES_PER_FRAME..(frame + 1) * SAMPLES_PER_FRAME {
            for h in 0..HARMONICS {
                let i = sample * HARMONICS + h;
                output[i] = sine[h] + amplitude * noise[i];
            }
        }
    }
    Ok(output)
}

fn source_spectrum_with_compute(
    source: &[f32],
    execution: &Execution,
) -> Result<(Vec<f32>, usize), String> {
    if source.len() <= 8 {
        return Err("HiFT excitation too short for reflection STFT".into());
    }
    #[cfg(feature = "vulkan")]
    if let Some(spectrum) = execution.run("sophon_hift_stft", |gpu| {
        let mut padded = Vec::with_capacity(source.len() + 16);
        padded.extend((1..=8).rev().map(|n| source[n]));
        padded.extend_from_slice(source);
        padded.extend((0..8).map(|n| source[source.len() - 2 - n]));
        gpu.spectrum(&padded, &hann(), source.len() / 4 + 1, 4, false)
    })? {
        return Ok((spectrum, source.len() / 4 + 1));
    }
    source_spectrum(source)
}
fn waveform_with_compute(
    spectral: &[f32],
    frames: usize,
    execution: &Execution,
) -> Result<Vec<f32>, String> {
    if frames < 2 || frames.checked_mul(18) != Some(spectral.len()) {
        return Err("invalid HiFT output spectrum".into());
    }
    #[cfg(feature = "vulkan")]
    if let Some(wave) = execution.run("sophon_hift_istft", |gpu| {
        let mut table = hann().to_vec();
        for cosine in [true, false] {
            table.extend((0..16).map(|n| {
                let (s, c) = (std::f32::consts::TAU * n as f32 / 16.0).sin_cos();
                if cosine {
                    c
                } else {
                    s
                }
            }));
        }
        let count = (frames - 1)
            .checked_mul(4)
            .ok_or("HiFT waveform overflow")?;
        gpu.custom(
            3,
            &[spectral, &table],
            count,
            &[u32::try_from(frames).map_err(|_| "HiFT frames overflow")?],
            count.div_ceil(64),
        )
    })? {
        return Ok(wave);
    }
    waveform(spectral, frames)
}

fn hann() -> [f32; 16] {
    std::array::from_fn(|n| {
        (0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / 16.0).cos()) as f32
    })
}
pub(crate) fn source_spectrum(source: &[f32]) -> Result<(Vec<f32>, usize), String> {
    if source.len() <= 8 {
        return Err("HiFT excitation too short for reflection STFT".into());
    }
    let frames = source.len() / 4 + 1;
    let mut output = vec![0.0; 18 * frames];
    let mut fft = RealFft::new(16).map_err(|e| format!("HiFT FFT: {e:?}"))?;
    let window = hann();
    for t in 0..frames {
        let mut input = [0.0; 16];
        for n in 0..16 {
            let p = (t * 4 + n) as isize - 8;
            let index = if p < 0 {
                -p as usize
            } else if p as usize >= source.len() {
                2 * source.len() - 2 - p as usize
            } else {
                p as usize
            };
            input[n] = source[index] * window[n];
        }
        let mut bins = [[0.0; 2]; 9];
        fft.complex(&input, &mut bins);
        for k in 0..9 {
            output[k * frames + t] = bins[k][0];
            output[(k + 9) * frames + t] = bins[k][1];
        }
    }
    Ok((output, frames))
}
pub(crate) fn waveform(spectral: &[f32], frames: usize) -> Result<Vec<f32>, String> {
    if frames < 2 || spectral.len() != 18 * frames {
        return Err("invalid HiFT output spectrum".into());
    }
    let mut fft = RealFft::new(16).map_err(|e| format!("HiFT FFT: {e:?}"))?;
    let window = hann();
    let len = (frames - 1) * 4 + 16;
    let mut output = vec![0.0; len];
    let mut envelope = vec![0.0; len];
    for t in 0..frames {
        let mut bins = [[0.0; 2]; 9];
        for k in 0..9 {
            let magnitude = spectral[k * frames + t].exp().min(100.0);
            let phase = spectral[(k + 9) * frames + t].sin();
            bins[k][0] = magnitude * phase.cos();
            bins[k][1] = magnitude * phase.sin();
        }
        let mut values = [0.0; 16];
        fft.inverse(&bins, &mut values);
        for n in 0..16 {
            let i = t * 4 + n;
            output[i] += values[n] * window[n];
            envelope[i] += window[n] * window[n];
        }
    }
    let end = len - 8;
    for i in 8..end {
        if envelope[i] < 1e-11 {
            return Err("HiFT iSTFT has a zero window envelope".into());
        }
        output[i] /= envelope[i];
    }
    Ok(output[8..end].to_vec())
}

fn trace(name: &str, shape: &[usize], values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        &format!("sophon.hift.{name}"),
        None,
        shape,
        values,
    ));
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, shape, values);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn causal_upsample_and_reflection_preserve_channel_layout() {
        assert_eq!(
            nearest(&[1., 2., 3., 4.], 2, 2, 2).unwrap(),
            [1., 1., 2., 2., 3., 3., 4., 4.]
        );
        assert_eq!(
            reflect_left_one(&[1., 2., 3., 4.], 2, 2).unwrap(),
            [2., 1., 2., 4., 3., 4.]
        );
        assert!(reflect_left_one(&[1.], 1, 1).is_err());
    }
    #[test]
    fn waveform_keeps_centered_istft_length_and_rejects_invalid_shapes() {
        let frames = 121;
        assert_eq!(
            waveform(&vec![0.0; 18 * frames], frames).unwrap().len(),
            480
        );
        assert!(waveform(&[], 0).is_err());
        assert!(validate_mel(&[0.; 80], 1, false).is_err());
        assert!(validate_mel(&[f32::NAN; 80], 1, true).is_err());
    }
    #[test]
    fn unvoiced_excitation_uses_uniform_noise_and_no_sine() {
        let noise = vec![0.6; 480 * 9];
        let mut phase = [0.; HARMONICS];
        let result = excitation(&[0.], &noise, &mut phase).unwrap();
        assert!(result.iter().all(|v| (*v - 0.02).abs() < 1e-7));
        assert!(excitation(&[1.], &[], &mut phase).is_err());
    }

    #[test]
    fn committed_stream_mel_keeps_the_tail_when_flow_revises_the_prefix() {
        let stream = HiFTStream {
            mel: (0..MEL).map(|channel| channel as f32).collect(),
            frames: 2,
            first_frame: 1,
            ..Default::default()
        };
        let prefix: Vec<_> = (0..MEL).flat_map(|_| [-1., -2., 3., 4.]).collect();
        for (channel, row) in stream.append_mel(&prefix, 4).chunks_exact(3).enumerate() {
            assert_eq!(row, [channel as f32, 3., 4.]);
        }
    }

    #[test]
    fn excitation_carries_phase_across_stream_chunks() {
        let pitch = [110.0, 7.0, 230.0];
        let split = 2 * SAMPLES_PER_FRAME * HARMONICS;
        let noise = vec![0.25; pitch.len() * SAMPLES_PER_FRAME * HARMONICS];
        let expected = excitation(&pitch, &noise, &mut [0.; HARMONICS]).unwrap();
        let mut phase = [0.; HARMONICS];
        let mut actual = excitation(&pitch[..2], &noise[..split], &mut phase).unwrap();
        actual.extend(excitation(&pitch[2..], &noise[split..], &mut phase).unwrap());
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(&a, b)| (a - b).abs() <= 1e-7));
    }

    #[test]
    #[ignore = "requires local HiFT GGUF weights"]
    fn real_hift_stream_bounds_history_and_matches_prefix_replay() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        use std::time::Instant;

        let compute = crate::models::sophon_realtime::tests::compute_policy();
        let source =
            crate::core::loader::GGUFLoader::from_file(&std::env::var("RMI_SOPHON_HIFT").unwrap())
                .unwrap();
        let hift = HiFT::load_with_compute(&source, compute).unwrap();
        let pool = ComputePool::new(4);
        let mut rng = StdRng::seed_from_u64(0);
        let frames = 104;
        let mel: Vec<_> = (0..MEL * frames)
            .map(|_| rng.gen_range(-7.0..-1.0))
            .collect();
        let noise: Vec<_> = (0..frames * SAMPLES_PER_FRAME * HARMONICS)
            .map(|_| rng.gen::<f32>())
            .collect();
        let mut stream = HiFTStream::default();
        let mut emitted = 0;
        let mut reference_time = std::time::Duration::ZERO;
        let mut stream_time = std::time::Duration::ZERO;
        let mut max_error = 0.0f64;
        let mut max_history = 0;
        for (frames, finalize) in [
            (20, false),
            (50, false),
            (80, false),
            (100, false),
            (104, true),
        ] {
            let prefix = crop_channels(&mel, MEL, 104, 0..frames);
            let pitch_frames = frames - if finalize { 0 } else { 3 };
            let started = Instant::now();
            let reference = hift
                .synthesize(
                    &prefix,
                    frames,
                    finalize,
                    &noise[..pitch_frames * SAMPLES_PER_FRAME * HARMONICS],
                    &pool,
                )
                .unwrap();
            reference_time += started.elapsed();
            let started = Instant::now();
            let actual = stream
                .push_until(&hift, &prefix, finalize, &noise, &pool, &|| false)
                .unwrap();
            stream_time += started.elapsed();
            let expected = &reference[emitted..];
            let output_frames = frames - if finalize { 0 } else { 8 };
            assert_eq!(reference.len(), output_frames * SAMPLES_PER_FRAME);
            assert_eq!(actual.len(), expected.len());
            let error: f64 = actual
                .iter()
                .zip(expected)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum();
            let norm: f64 = expected.iter().map(|&v| f64::from(v).powi(2)).sum();
            let relative_rmse = (error / norm).sqrt();
            assert!(
                relative_rmse <= 0.01,
                "frames={frames}, rRMSE={relative_rmse}"
            );
            max_error = max_error.max(relative_rmse);
            let retained = stream.mel.len() / MEL;
            max_history = max_history.max(retained);
            assert!(
                retained <= 72,
                "HiFT retained {retained} frames after a {frames}-frame prefix"
            );
            assert!(stream.source.len() <= 69 * SAMPLES_PER_FRAME);
            emitted = reference.len();
        }
        println!(
            "{compute:?}: {emitted} samples, {max_history} retained mel frames, waveform rRMSE {max_error:.8e}, prefix replay {:.3}s, stream {:.3}s",
            reference_time.as_secs_f64(),
            stream_time.as_secs_f64()
        );
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod device_tests {
    use super::*;
    use crate::{compute::ComputePolicy, models::sophon_realtime::tests::assert_close};

    #[test]
    #[ignore = "requires a hardware Vulkan device"]
    fn vulkan_hift_spectra_preserve_centering_layout_and_overlap() {
        let gpu = Execution::new(ComputePolicy::Vulkan).unwrap();
        for length in [9, 36, 480] {
            let source: Vec<_> = (0..length).map(|n| (n as f32 * 0.17).sin() * 0.4).collect();
            let expected = source_spectrum(&source).unwrap();
            let actual = source_spectrum_with_compute(&source, &gpu).unwrap();
            assert_eq!(actual.1, expected.1);
            assert_close(&actual.0, &expected.0);
            let frames = expected.1;
            let spectral: Vec<_> = (0..frames * 18)
                .map(|n| (n as f32 * 0.27).cos() - 2.0)
                .collect();
            let expected = waveform(&spectral, frames).unwrap();
            let actual = waveform_with_compute(&spectral, frames, &gpu).unwrap();
            assert_eq!(actual.len(), (frames - 1) * 4);
            assert_close(&actual, &expected);
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a real HiFT GGUF and full CPU speech trace"]
    fn real_hift_device_replays_identical_inputs() {
        let path = std::env::var("RMI_SOPHON_HIFT_TRACE").unwrap();
        let records: Vec<serde_json::Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let values = |name: &str| {
            let row = records.iter().find(|row| row["name"] == name).unwrap();
            let bytes = std::fs::read(row["binary_path"].as_str().unwrap()).unwrap();
            bytes
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let metric = |name: &str, a: &[f32], b: &[f32]| {
            let e: f64 = a
                .iter()
                .zip(b)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum();
            let n: f64 = b.iter().map(|&v| f64::from(v).powi(2)).sum();
            println!("{name}: rRMSE={}", (e / n).sqrt());
        };
        let execution = Execution::new(ComputePolicy::Vulkan).unwrap();
        let spectral = values("sophon.hift.spectrum");
        let frames = spectral.len() / 18;
        let expected = waveform(&spectral, frames).unwrap();
        let actual = waveform_with_compute(&spectral, frames, &execution).unwrap();
        metric("identical spectrum", &actual, &expected);
        assert_close(&actual, &expected);
        let source =
            crate::core::loader::GGUFLoader::from_file(&std::env::var("RMI_SOPHON_HIFT").unwrap())
                .unwrap();
        let model = HiFT::load_with_compute(&source, ComputePolicy::Vulkan).unwrap();
        let mel = values("sophon.flow.mel");
        let excitation = values("sophon.hift.source");
        let actual = model
            .decode(
                &mel,
                mel.len() / 80,
                &excitation,
                true,
                &ComputePool::new(4),
            )
            .unwrap();
        let expected = values("sophon.hift.waveform");
        metric("identical mel and source", &actual, &expected);
        assert_close(&actual, &expected);
    }
}
