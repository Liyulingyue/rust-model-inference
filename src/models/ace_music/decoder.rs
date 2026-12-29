//! The spectrogram decoder.
//!
//! The release's decoder is the EAR_VAE2 spectral decoder: a one-dimensional
//! bottleneck over the latents, a split into eight frequency bands, seven
//! residual upsampling stages and a 7x7 head that predicts the two
//! channels' complex spectra.  The waveform comes out of a centered inverse
//! STFT.
//!
//! Two things about the release's bundle are worth writing down, because
//! both are invisible in the shapes:
//!
//! * the **SnakeBeta** activations are stored *folded*: the exponential of
//!   `alpha` and `1 / (beta + eps)`, so the activation only multiplies;
//! * the convolution weights are stored **permuted**: `(out, h, w, in)`,
//!   which torch wants as `(out, in, h, w)` for a convolution and as
//!   `(in, out, h, w)` for a transposed one.
//!
//! The engine undoes both when it loads the weights, the way the upstream's
//! own loader does.
//!
//! The activations and the convolutions work on a `[channels, time, freq]`
//! map; the bottleneck works on a `[time, channels]` one, because its two
//! convolutions are one-by-one and a channel-major row is what makes them
//! a matrix product.

use std::sync::Arc;

use crate::core::tensor::{load_f32_tensor_flat, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::audio::frontend::RealFft;
use crate::ops::nn::{conv2d, conv_transpose2d_phases};

/// The decoder's 2-D convolution.
///
/// The plane-wise form walks the map's contiguous axis instead of one
/// output element at a time, and it is the shared kernel's arithmetic, so
/// the numbers do not move.  A shape it does not cover falls back to the
/// shared kernel.
fn conv2d_fast(
    pool: &ComputePool,
    input: &[f32],
    input_shape: [usize; 3],
    weight: &[f32],
    weight_shape: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    padding: [usize; 2],
) -> Result<(Vec<f32>, [usize; 3]), String> {
    match crate::ops::nn::conv2d_plane(
        pool,
        input,
        input_shape,
        weight,
        weight_shape,
        bias,
        stride,
        padding,
        [1, 1],
        1,
    ) {
        Some(result) => Ok(result),
        None => conv2d(
            pool,
            input,
            input_shape,
            weight,
            weight_shape,
            bias,
            stride,
            padding,
            [1, 1],
            1,
        ),
    }
}

/// The decoder's namespace inside the package.
const DECODER_PREFIX: &str = "decoder.";

/// The decoder's seven stream stages: the input and output channel
/// multipliers, the time and frequency stride and the input frequency
/// divisor.
const STREAM_SPECS: [(usize, usize, (usize, usize), usize); 7] = [
    (8, 8, (2, 2), 256),
    (8, 4, (2, 2), 128),
    (4, 4, (1, 2), 64),
    (4, 4, (1, 2), 32),
    (4, 2, (1, 4), 16),
    (2, 2, (1, 2), 4),
    (2, 1, (1, 2), 2),
];

/// One residual decoder block.
struct Block {
    /// The activation's per-frequency-bin scale.
    alpha: Vec<f32>,
    /// The activation's per-frequency-bin reciprocal beta.
    inverse_beta: Vec<f32>,
    /// The 3x3 convolution, `(out, in, 3, 3)`.
    conv1: Vec<f32>,
    conv1_bias: Vec<f32>,
    /// The transposed convolution's phases.
    ///
    /// The transposed convolution is `stride.0 * stride.1` plane-wise
    /// correlations, one per phase; the phases are the shared kernel's
    /// arithmetic, so the numbers do not move.
    transposed: Vec<crate::ops::nn::TransposePhase>,
    transposed_bias: Vec<f32>,
    /// The shortcut's 1x1 convolution, when the block has one.
    projection: Option<(Vec<f32>, Vec<f32>)>,
    /// The time and frequency stride.
    stride: (usize, usize),
    /// The transposed convolution's padding.
    padding: (usize, usize),
    /// The transposed convolution's kernel.
    kernel: (usize, usize),
}

/// The spectrogram decoder.
pub struct SpecDecoder {
    /// The bottleneck's first activation, per channel.
    bottleneck_alpha: Vec<f32>,
    bottleneck_inverse_beta: Vec<f32>,
    /// The bottleneck's second activation, per channel.
    bottleneck_act2_alpha: Vec<f32>,
    bottleneck_act2_inverse_beta: Vec<f32>,
    /// The bottleneck's 1x1 convolutions, `(out, in)`.
    bottleneck_conv1: Vec<f32>,
    bottleneck_conv1_bias: Vec<f32>,
    bottleneck_conv2: Vec<f32>,
    bottleneck_conv2_bias: Vec<f32>,
    bottleneck_shortcut: Vec<f32>,
    bottleneck_shortcut_bias: Vec<f32>,
    /// The block that splits the bottleneck into eight frequency bands.
    pre_split: Block,
    /// The seven upsampling stages.
    stream: Vec<Block>,
    /// The 7x7 head, `(out, in, 7, 7)`.
    output_conv: Vec<f32>,
    output_conv_bias: Vec<f32>,
    /// The decoder's width.
    width: usize,
    /// The latent's width.
    latent_channels: usize,
    /// The FFT size.
    fft_size: usize,
    /// The hop size.
    hop_size: usize,
    /// The samples one latent frame carries.
    samples_per_latent: usize,
}

/// The decoder's profiling: the time each stage took.
///
/// The decoder is the song route's largest cost on the CPU, so the profile
/// says where the time goes: `RMI_ACE_DECODER_PROFILE=1` prints one line
/// per stage.
struct DecoderProfile {
    start: std::time::Instant,
    enabled: bool,
}

impl DecoderProfile {
    fn new() -> Self {
        Self {
            start: std::time::Instant::now(),
            enabled: std::env::var_os("RMI_ACE_DECODER_PROFILE").is_some(),
        }
    }

    fn mark(&self, label: &str) {
        if self.enabled {
            eprintln!(
                "[ace-music] decoder profile: {label} {:.3} s",
                self.start.elapsed().as_secs_f64()
            );
        }
    }
}

impl SpecDecoder {
    /// Load the decoder.
    pub fn from_source(source: &dyn TensorSource) -> Result<Self, String> {
        let width = metadata_usize(source, "ace_music.decoder.width")?;
        let latent_channels = metadata_usize(source, "ace_music.decoder.latent_channels")?;
        let fft_size = metadata_usize(source, "ace_music.decoder.fft_size")?;
        let hop_size = metadata_usize(source, "ace_music.decoder.hop_size")?;
        let samples_per_latent = metadata_usize(source, "ace_music.decoder.samples_per_latent")?;
        let raw_bins = fft_size / 2;

        let bottleneck_alpha = snake(source, "bottleneck_block.act.alpha")?;
        let bottleneck_inverse_beta = snake(source, "bottleneck_block.act.inverse_beta")?;
        let bottleneck_act2_alpha = snake(source, "bottleneck_block.act2.alpha")?;
        let bottleneck_act2_inverse_beta = snake(source, "bottleneck_block.act2.inverse_beta")?;
        let wide = 64 * width;
        let bottleneck_conv1 = matrix(
            source,
            "bottleneck_block.conv1.weight",
            wide,
            latent_channels,
        )?;
        let bottleneck_conv1_bias = bias(source, "bottleneck_block.conv1.bias", wide)?;
        let bottleneck_conv2 = matrix(source, "bottleneck_block.conv2.weight", wide, wide)?;
        let bottleneck_conv2_bias = bias(source, "bottleneck_block.conv2.bias", wide)?;
        let bottleneck_shortcut = matrix(
            source,
            "bottleneck_block.shortcut.weight",
            wide,
            latent_channels,
        )?;
        let bottleneck_shortcut_bias = bias(source, "bottleneck_block.shortcut.bias", wide)?;

        let pre_split = Block::load(
            source,
            "pre_split_block",
            16 * width,
            8 * width,
            (1, 1),
            raw_bins / 256,
        )?;

        let mut stream = Vec::with_capacity(STREAM_SPECS.len());
        for (index, (in_mult, out_mult, stride, divisor)) in STREAM_SPECS.iter().enumerate() {
            let in_ch = in_mult * width;
            let out_ch = out_mult * width;
            stream.push(Block::load(
                source,
                &format!("decoder_stream.{index}"),
                out_ch,
                in_ch,
                *stride,
                raw_bins / divisor,
            )?);
        }

        let output_conv = conv_weight(source, "output_conv.weight", 2, width, 7, 7)?;
        let output_conv_bias = bias(source, "output_conv.bias", 2)?;

        Ok(Self {
            bottleneck_alpha,
            bottleneck_inverse_beta,
            bottleneck_act2_alpha,
            bottleneck_act2_inverse_beta,
            bottleneck_conv1,
            bottleneck_conv1_bias,
            bottleneck_conv2,
            bottleneck_conv2_bias,
            bottleneck_shortcut,
            bottleneck_shortcut_bias,
            pre_split,
            stream,
            output_conv,
            output_conv_bias,
            width,
            latent_channels,
            fft_size,
            hop_size,
            samples_per_latent,
        })
    }

    /// The decoder's width.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The samples one latent frame carries.
    pub fn samples_per_latent(&self) -> usize {
        self.samples_per_latent
    }

    /// The latent's width.
    pub fn latent_channels(&self) -> usize {
        self.latent_channels
    }

    /// Decode one window of latents into a stereo waveform.
    ///
    /// `latent` holds `frames` rows of `latent_channels` values. The result
    /// is the interleaved stereo waveform: `frames * samples_per_latent`
    /// samples of two channels.
    pub fn decode(
        &self,
        latent: &[f32],
        frames: usize,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        if frames == 0 {
            return Err("the decoder needs at least one latent frame".into());
        }
        if latent.len() != frames * self.latent_channels {
            return Err("the decoder's latents do not match their frame count".into());
        }

        let profile = DecoderProfile::new();

        // The bottleneck: two 1x1 convolutions over the channels, with the
        // shortcut added at the end.  The first activation sits on the
        // latents themselves and the second on the first convolution's
        // output, so they carry different numbers of channels.
        let wide = 64 * self.width;
        let mut activated = latent.to_vec();
        for index in 0..activated.len() {
            let channel = index % self.latent_channels;
            let alpha = self.bottleneck_alpha[channel];
            let inverse = self.bottleneck_inverse_beta[channel];
            let scaled = activated[index] * alpha;
            let sine = scaled.sin();
            activated[index] = sine * sine * inverse + activated[index];
        }
        let mut x = vec![0.0f32; frames * wide];
        for time in 0..frames {
            let input = &activated[time * self.latent_channels..];
            for out in 0..wide {
                let weight = &self.bottleneck_conv1[out * self.latent_channels..];
                x[time * wide + out] =
                    crate::ops::dot::dot_f32(weight, input, self.latent_channels)
                        + self.bottleneck_conv1_bias[out];
            }
        }
        for index in 0..x.len() {
            let channel = index % wide;
            let alpha = self.bottleneck_act2_alpha[channel];
            let inverse = self.bottleneck_act2_inverse_beta[channel];
            let scaled = x[index] * alpha;
            let sine = scaled.sin();
            x[index] = sine * sine * inverse + x[index];
        }
        let mut hidden = vec![0.0f32; frames * wide];
        for time in 0..frames {
            let input = &x[time * wide..];
            for out in 0..wide {
                let weight = &self.bottleneck_conv2[out * wide..];
                hidden[time * wide + out] =
                    crate::ops::dot::dot_f32(weight, input, wide) + self.bottleneck_conv2_bias[out];
            }
        }
        for time in 0..frames {
            let input = &latent[time * self.latent_channels..];
            for out in 0..wide {
                let weight = &self.bottleneck_shortcut[out * self.latent_channels..];
                let value = crate::ops::dot::dot_f32(weight, input, self.latent_channels)
                    + self.bottleneck_shortcut_bias[out];
                hidden[time * wide + out] += value;
            }
        }

        // The bottleneck's channels are eight frequency bands: the upstream
        // reshapes `(B, 64*C0, T)` into `(B, 8*C0, 8, T)` and permutes it.
        let band_channels = 8 * self.width;
        let mut z = vec![0.0f32; band_channels * frames * 8];
        for time in 0..frames {
            for band in 0..8 {
                for channel in 0..band_channels {
                    let source = hidden[time * wide + channel * 8 + band];
                    z[(channel * frames + time) * 8 + band] = source;
                }
            }
        }

        profile.mark("the bottleneck");
        if std::env::var_os("RMI_ACE_DECODER_TRACE").is_some() {
            eprintln!("[ace-music] decoder: the bottleneck is done");
        }
        let (z, shape) = self
            .pre_split
            .forward(&z, [band_channels, frames, 8], pool)?;
        let channels = shape[0];
        let time = shape[1];
        let freq = shape[2];

        // The two channels are independent, so one branch runs at a time.
        let mut heads = Vec::with_capacity(2);
        for half in 0..2 {
            let mut branch = vec![0.0f32; (channels / 2) * time * freq];
            for channel in 0..channels / 2 {
                for index in 0..time * freq {
                    branch[channel * time * freq + index] =
                        z[(channel + half * channels / 2) * time * freq + index];
                }
            }
            let (branch, shape) = self.branch(&branch, [channels / 2, time, freq], pool)?;
            let (head, head_shape) = conv2d_fast(
                pool,
                &branch,
                shape,
                &self.output_conv,
                [2, self.width, 7, 7],
                Some(&self.output_conv_bias),
                [1, 1],
                [3, 3],
            )?;
            profile.mark(&format!("the head (half {half})"));
            heads.push((head, head_shape));
        }

        // The two channels' complex spectra, transposed to (bins, frames)
        // and padded with the Nyquist bin the head omits.  The head's two
        // channels are the real and the imaginary part; the two branches
        // are the left and the right speaker.
        let (_, head_shape) = &heads[0];
        let head_time = head_shape[1];
        let head_bins = head_shape[2];
        let mut waveforms = Vec::with_capacity(2);
        for (head, _) in &heads {
            let mut spectrum = vec![[0.0f32; 2]; (head_bins + 1) * head_time];
            for time_index in 0..head_time {
                for bin in 0..head_bins {
                    // The head's layout is (real and imaginary, time, bins).
                    let base = time_index * head_bins + bin;
                    let real = head[base];
                    let imaginary = head[head_time * head_bins + base];
                    spectrum[bin * head_time + time_index] = [real, imaginary];
                }
            }
            // The spectrum, so a divergence can be told apart from the
            // inverse STFT's.
            if let Some(path) = std::env::var_os("RMI_ACE_DECODER_SPECTRUM_DUMP") {
                use std::io::Write;
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .unwrap();
                for value in &spectrum {
                    let _ = file.write_all(&value[0].to_le_bytes());
                    let _ = file.write_all(&value[1].to_le_bytes());
                }
            }
            waveforms.push(self.istft(&spectrum, head_time, head_bins + 1, frames)?);
        }

        // The interleaved stereo waveform.
        let samples = waveforms[0].len();
        let mut output = vec![0.0f32; samples * 2];
        for index in 0..samples {
            output[index * 2] = waveforms[0][index];
            output[index * 2 + 1] = waveforms[1][index];
        }
        Ok(output)
    }

    /// The seven upsampling stages.
    fn branch(
        &self,
        z: &[f32],
        shape: [usize; 3],
        pool: &Arc<ComputePool>,
    ) -> Result<(Vec<f32>, [usize; 3]), String> {
        let profile = DecoderProfile::new();
        let mut current = z.to_vec();
        let mut shape = shape;
        for (index, block) in self.stream.iter().enumerate() {
            let (values, next) = block.forward(&current, shape, pool)?;
            current = values;
            shape = next;
            profile.mark(&format!("the stream's stage {index}"));
            if std::env::var_os("RMI_ACE_DECODER_TRACE").is_some() {
                eprintln!(
                    "[ace-music] decoder: stage {index} is {}x{}x{}",
                    shape[0], shape[1], shape[2]
                );
            }
        }
        Ok((current, shape))
    }

    /// The centered inverse STFT.
    ///
    /// The upstream's `istft_center_true`: the frames are overlapped and
    /// added with the window, the sum is divided by the window's envelope
    /// and the head's `n_fft / 2` samples are trimmed, so the result starts
    /// at the original sample zero.
    fn istft(
        &self,
        spectrum: &[[f32; 2]],
        frames: usize,
        bins: usize,
        latent_frames: usize,
    ) -> Result<Vec<f32>, String> {
        let n_fft = self.fft_size;
        let hop = self.hop_size;
        let window = hann(n_fft);
        let mut fft = RealFft::new(n_fft).map_err(|error| format!("ACE-Music FFT: {error:?}"))?;
        let length = (frames - 1) * hop + n_fft;
        let mut signal = vec![0.0f32; length];
        let mut envelope = vec![0.0f32; length];
        let mut frame = vec![0.0f32; n_fft];
        let mut bins_buffer = vec![[0.0f32; 2]; n_fft / 2 + 1];
        for index in 0..frames {
            for bin in 0..bins {
                bins_buffer[bin] = spectrum[bin * frames + index];
            }
            fft.inverse(&bins_buffer, &mut frame);
            let offset = index * hop;
            for sample in 0..n_fft {
                let position = offset + sample;
                if position < length {
                    signal[position] += frame[sample] * window[sample];
                }
            }
        }
        for index in 0..frames {
            let offset = index * hop;
            for sample in 0..n_fft {
                let position = offset + sample;
                if position < length {
                    envelope[position] += window[sample] * window[sample];
                }
            }
        }
        // The head's padding: the samples before the first frame's centre.
        let trim = n_fft / 2;
        let samples = latent_frames * self.samples_per_latent;
        let mut output = vec![0.0f32; samples];
        for index in 0..samples {
            let position = index + trim;
            let value = if position < length && envelope[position] > 0.0 {
                signal[position] / envelope[position]
            } else {
                0.0
            };
            output[index] = value;
        }
        Ok(output)
    }
}

impl Block {
    /// Load one block.
    fn load(
        source: &dyn TensorSource,
        name: &str,
        out_ch: usize,
        in_ch: usize,
        stride: (usize, usize),
        freq_bins: usize,
    ) -> Result<Self, String> {
        let alpha = snake(source, &format!("{name}.act.alpha"))?;
        let inverse_beta = snake(source, &format!("{name}.act.inverse_beta"))?;
        if alpha.len() != freq_bins {
            return Err(format!(
                "{name}: the activation has {} bins, expected {freq_bins}",
                alpha.len()
            ));
        }
        let conv1 = conv_weight(source, &format!("{name}.conv1.weight"), out_ch, in_ch, 3, 3)?;
        let conv1_bias = bias(source, &format!("{name}.conv1.bias"), out_ch)?;
        let kernel_t = 3.max(2 * stride.0);
        let kernel_f = 3.max(2 * stride.1);
        let transposed = transposed_weight(
            source,
            &format!("{name}.transposed_conv.weight"),
            out_ch,
            out_ch,
            kernel_t,
            kernel_f,
        )?;
        // The transposed convolution's phases are packed once, here: the
        // hot loop reads them directly.
        let transposed = crate::ops::nn::transpose_phases(
            &transposed,
            out_ch,
            out_ch,
            [kernel_t, kernel_f],
            [stride.0, stride.1],
        );
        let transposed_bias = bias(source, &format!("{name}.transposed_conv.bias"), out_ch)?;
        let projection = if in_ch != out_ch || stride != (1, 1) {
            Some((
                matrix(source, &format!("{name}.projection.weight"), out_ch, in_ch)?,
                bias(source, &format!("{name}.projection.bias"), out_ch)?,
            ))
        } else {
            None
        };
        Ok(Self {
            alpha,
            inverse_beta,
            conv1,
            conv1_bias,
            transposed,
            transposed_bias,
            projection,
            stride,
            padding: ((kernel_t - stride.0) / 2, (kernel_f - stride.1) / 2),
            kernel: (kernel_t, kernel_f),
        })
    }

    /// The block's forward.
    fn forward(
        &self,
        x: &[f32],
        shape: [usize; 3],
        pool: &Arc<ComputePool>,
    ) -> Result<(Vec<f32>, [usize; 3]), String> {
        let [channels, time, freq] = shape;
        let out_ch = self.conv1_bias.len();

        // The shortcut: a 1x1 convolution at the input's resolution, then
        // the nearest upsample.
        let mut shortcut = match &self.projection {
            Some((weight, bias)) => {
                let (values, _) = conv2d_fast(
                    pool,
                    x,
                    shape,
                    weight,
                    [out_ch, channels, 1, 1],
                    Some(bias),
                    [1, 1],
                    [0, 0],
                )?;
                values
            }
            None => x.to_vec(),
        };
        let mut shortcut_shape = if self.projection.is_some() {
            [out_ch, shape[1], shape[2]]
        } else {
            shape
        };
        if self.stride != (1, 1) {
            shortcut = upsample_nearest(&shortcut, shortcut_shape, self.stride);
            shortcut_shape = [
                shortcut_shape[0],
                shortcut_shape[1] * self.stride.0,
                shortcut_shape[2] * self.stride.1,
            ];
        }

        let profile = DecoderProfile::new();

        // The activation, the 3x3 convolution, the activation again and the
        // transposed convolution.
        let branch = snake2d(x, &self.alpha, &self.inverse_beta, shape);
        profile.mark("  the first activation");
        let (branch, branch_shape) = conv2d_fast(
            pool,
            &branch,
            shape,
            &self.conv1,
            [out_ch, channels, 3, 3],
            Some(&self.conv1_bias),
            [1, 1],
            [1, 1],
        )?;
        profile.mark("  the 3x3 convolution");
        let branch = snake2d(&branch, &self.alpha, &self.inverse_beta, branch_shape);
        profile.mark("  the second activation");
        let (branch, transposed_shape) = conv_transpose2d_phases(
            pool,
            &branch,
            [branch_shape[0], branch_shape[1], branch_shape[2]],
            &self.transposed,
            out_ch,
            out_ch,
            Some(&self.transposed_bias),
            [self.kernel.0, self.kernel.1],
            [self.stride.0, self.stride.1],
            [self.padding.0, self.padding.1],
        )?;
        profile.mark("  the transposed convolution");
        let mut branch = branch;
        let mut branch_shape = transposed_shape;

        // The transposed convolution can be a pixel larger than the
        // shortcut; the upstream crops it from the centre.
        if branch_shape[1] != shortcut_shape[1] || branch_shape[2] != shortcut_shape[2] {
            let start_t = (branch_shape[1] - shortcut_shape[1]) / 2;
            let start_f = (branch_shape[2] - shortcut_shape[2]) / 2;
            let mut cropped =
                vec![0.0f32; shortcut_shape[0] * shortcut_shape[1] * shortcut_shape[2]];
            for channel in 0..shortcut_shape[0] {
                for time_index in 0..shortcut_shape[1] {
                    for freq_index in 0..shortcut_shape[2] {
                        let source = (channel * branch_shape[1] + time_index + start_t)
                            * branch_shape[2]
                            + freq_index
                            + start_f;
                        let target = (channel * shortcut_shape[1] + time_index) * shortcut_shape[2]
                            + freq_index;
                        cropped[target] = branch[source];
                    }
                }
            }
            branch = cropped;
            branch_shape = shortcut_shape;
        }

        for (index, value) in branch.iter_mut().enumerate() {
            *value += shortcut[index];
        }
        profile.mark("  the residual add");
        Ok((branch, branch_shape))
    }
}

/// The SnakeBeta activation over a `[channels, time, freq]` map.
fn snake2d(x: &[f32], alpha: &[f32], inverse_beta: &[f32], shape: [usize; 3]) -> Vec<f32> {
    let freq = shape[2];
    let mut out = x.to_vec();
    for index in 0..out.len() {
        let bin = index % freq;
        let scaled = out[index] * alpha[bin];
        let sine = scaled.sin();
        out[index] = sine * sine * inverse_beta[bin] + out[index];
    }
    out
}

/// The nearest-neighbour upsample of a `[channels, time, freq]` map.
fn upsample_nearest(x: &[f32], shape: [usize; 3], stride: (usize, usize)) -> Vec<f32> {
    let [channels, time, freq] = shape;
    let out_time = time * stride.0;
    let out_freq = freq * stride.1;
    let mut out = vec![0.0f32; channels * out_time * out_freq];
    for channel in 0..channels {
        for time_index in 0..time {
            for freq_index in 0..freq {
                let value = x[(channel * time + time_index) * freq + freq_index];
                for time_step in 0..stride.0 {
                    for freq_step in 0..stride.1 {
                        let target = (channel * out_time + time_index * stride.0 + time_step)
                            * out_freq
                            + freq_index * stride.1
                            + freq_step;
                        out[target] = value;
                    }
                }
            }
        }
    }
    out
}

/// The Hann window, the periodic one torch's `hann_window` builds.
fn hann(size: usize) -> Vec<f32> {
    (0..size)
        .map(|index| {
            let angle = index as f32 * (std::f64::consts::TAU / size as f64) as f32;
            0.5 - 0.5 * crate::ops::rope::rope_sin_cos_sleef(angle).0
        })
        .collect()
}

/// Load one of the decoder's matrices, `(out, in)`.
fn matrix(
    source: &dyn TensorSource,
    name: &str,
    out_ch: usize,
    in_ch: usize,
) -> Result<Vec<f32>, String> {
    load_f32_tensor_flat(source, &format!("{DECODER_PREFIX}{name}"), out_ch * in_ch)
}

/// Load one of the decoder's biases.
fn bias(source: &dyn TensorSource, name: &str, len: usize) -> Result<Vec<f32>, String> {
    load_f32_tensor_flat(source, &format!("{DECODER_PREFIX}{name}"), len)
}

/// Load one of the decoder's activation tables.
fn snake(source: &dyn TensorSource, name: &str) -> Result<Vec<f32>, String> {
    let full = format!("{DECODER_PREFIX}{name}");
    let info = source
        .tensor_info(&full)
        .ok_or_else(|| format!("Missing {full}"))?;
    let count = info
        .dims
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim as u64))
        .ok_or_else(|| format!("Invalid tensor dims for {full}"))?;
    load_f32_tensor_flat(source, &full, count as usize)
}

/// Load a convolution's weight, in torch's `(out, in, kh, kw)` layout.
///
/// The bundle stores it as `(out, kh, kw, in)`.
fn conv_weight(
    source: &dyn TensorSource,
    name: &str,
    out_ch: usize,
    in_ch: usize,
    kernel_h: usize,
    kernel_w: usize,
) -> Result<Vec<f32>, String> {
    let stored = load_f32_tensor_flat(
        source,
        &format!("{DECODER_PREFIX}{name}"),
        out_ch * kernel_h * kernel_w * in_ch,
    )?;
    let mut out = vec![0.0f32; out_ch * in_ch * kernel_h * kernel_w];
    for out_index in 0..out_ch {
        for in_index in 0..in_ch {
            for kernel_y in 0..kernel_h {
                for kernel_x in 0..kernel_w {
                    let stored_index = ((out_index * kernel_h + kernel_y) * kernel_w + kernel_x)
                        * in_ch
                        + in_index;
                    let target = ((out_index * in_ch + in_index) * kernel_h + kernel_y) * kernel_w
                        + kernel_x;
                    out[target] = stored[stored_index];
                }
            }
        }
    }
    Ok(out)
}

/// Load a transposed convolution's weight, in torch's `(in, out, kh, kw)`
/// layout.
///
/// The bundle stores it as `(out, kh, kw, in)`, the same layout a plain
/// convolution uses.
fn transposed_weight(
    source: &dyn TensorSource,
    name: &str,
    out_ch: usize,
    in_ch: usize,
    kernel_h: usize,
    kernel_w: usize,
) -> Result<Vec<f32>, String> {
    let stored = load_f32_tensor_flat(
        source,
        &format!("{DECODER_PREFIX}{name}"),
        out_ch * kernel_h * kernel_w * in_ch,
    )?;
    let mut out = vec![0.0f32; in_ch * out_ch * kernel_h * kernel_w];
    for out_index in 0..out_ch {
        for in_index in 0..in_ch {
            for kernel_y in 0..kernel_h {
                for kernel_x in 0..kernel_w {
                    let stored_index = ((out_index * kernel_h + kernel_y) * kernel_w + kernel_x)
                        * in_ch
                        + in_index;
                    let target = ((in_index * out_ch + out_index) * kernel_h + kernel_y) * kernel_w
                        + kernel_x;
                    out[target] = stored[stored_index];
                }
            }
        }
    }
    Ok(out)
}

/// Read one unsigned metadata value.
fn metadata_usize(source: &dyn TensorSource, key: &str) -> Result<usize, String> {
    source
        .metadata(key)
        .and_then(|value| value.to_u64())
        .map(|value| value as usize)
        .ok_or_else(|| format!("Missing {key} metadata"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The streaming windows slide and the last one ends at the song.
    #[test]
    fn the_streaming_windows_slide() {
        let windows = streaming_windows(300, 128, 32);
        assert_eq!(
            windows,
            vec![
                Window {
                    start: 0,
                    end: 128,
                    stable: 112
                },
                Window {
                    start: 96,
                    end: 224,
                    stable: 208
                },
                Window {
                    start: 172,
                    end: 300,
                    stable: 300
                },
            ]
        );
    }

    /// A song shorter than one window is one window.
    #[test]
    fn a_short_song_is_one_window() {
        let windows = streaming_windows(100, 128, 32);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].start, 0);
        assert_eq!(windows[0].end, 100);
        assert_eq!(windows[0].stable, 100);
    }

    /// The windows cover the song without a gap.
    ///
    /// The upstream's `iter_pcm` hands the overlap to the window after it: the
    /// next window decodes the frames the window before already published,
    /// and publishes from where the window before stopped. So the published
    /// boundary only moves forward, and it never passes the next window's
    /// end -- a frame is never left without audio.
    #[test]
    fn the_windows_cover_the_song() {
        let windows = streaming_windows(1000, 128, 32);
        assert_eq!(windows[0].start, 0);
        assert_eq!(windows.last().unwrap().end, 1000);
        assert_eq!(windows.last().unwrap().stable, 1000);
        for pair in windows.windows(2) {
            // The next window re-decodes the overlap, but the published
            // samples stay with the window that published them.
            assert!(pair[1].start <= pair[0].stable);
            // The published boundary moves forward, and every published
            // frame is inside the window that published it.
            assert!(pair[0].stable <= pair[1].stable);
            assert!(pair[0].stable <= pair[1].end);
        }
    }
}

/// The decoder's window size, for the streaming player.
pub fn chunk_frames(source: &dyn TensorSource) -> Result<usize, String> {
    metadata_usize(source, "ace_music.decoder.chunk_frames")
}

/// The decoder's window overlap.
pub fn chunk_overlap(source: &dyn TensorSource) -> Result<usize, String> {
    metadata_usize(source, "ace_music.decoder.chunk_overlap")
}

/// One streaming window: the frames it decodes and the frames it owns.
///
/// `start` and `end` are the window's frame range and `stable` is the first
/// frame the window does **not** own -- the frames before it stay with the
/// window before, so the published audio never moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    /// The window's first frame.
    pub start: usize,
    /// The window's last frame, exclusive.
    pub end: usize,
    /// The first frame the window does not own.
    pub stable: usize,
}

/// The streaming windows of one song.
///
/// The upstream's `iter_pcm`: the window slides by `chunk - overlap` frames
/// and the last window ends at the song's end. Every window but the last
/// hands over half of its overlap to the next one, so the frames a window
/// publishes are never rewritten.
pub fn streaming_windows(total: usize, chunk: usize, overlap: usize) -> Vec<Window> {
    if total == 0 {
        return Vec::new();
    }
    let last = total.saturating_sub(chunk);
    let step = chunk.saturating_sub(overlap).max(1);
    let mut starts = Vec::new();
    let mut start = 0;
    while start < last {
        starts.push(start);
        start += step;
    }
    starts.push(last);
    starts
        .into_iter()
        .map(|start| {
            let end = (start + chunk).min(total);
            let stable = if start == last {
                end
            } else {
                end.saturating_sub(overlap / 2)
            };
            Window { start, end, stable }
        })
        .collect()
}

/// Decode a song's latents window by window.
///
/// The upstream's `iter_pcm`: every window but the last hands over half of
/// its overlap to the next one, so the samples a window publishes are never
/// rewritten by the window after it.
pub fn decode_stream(
    decoder: &SpecDecoder,
    latent: &[f32],
    frames: usize,
    chunk: usize,
    overlap: usize,
    pool: &Arc<ComputePool>,
) -> Result<Vec<f32>, String> {
    let per_frame = decoder.samples_per_latent();
    let mut output = Vec::new();
    // The published position, in samples.
    let mut position = 0usize;
    for window in streaming_windows(frames, chunk, overlap) {
        if window.stable * per_frame <= position {
            continue;
        }
        let slice = &latent
            [window.start * decoder.latent_channels()..window.end * decoder.latent_channels()];
        let audio = decoder.decode(slice, window.end - window.start, pool)?;
        if std::env::var_os("RMI_ACE_DECODER_PROFILE").is_some() {
            eprintln!(
                "[ace-music] decoder profile: the window {}..{} is done",
                window.start, window.end
            );
        }
        // The decoder's waveform is interleaved, so a sample is two values.
        let from = (position - window.start * per_frame) * 2;
        let to = (window.stable - window.start) * per_frame * 2;
        output.extend_from_slice(&audio[from..to]);
        position = window.stable * per_frame;
    }
    Ok(output)
}
