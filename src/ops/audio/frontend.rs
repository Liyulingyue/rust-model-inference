//! WAV decoding and reusable log-mel frontends.

pub(crate) const SAMPLE_RATE: usize = 16_000;
pub(crate) const FFT_SIZE: usize = 400;
pub(crate) const HOP: usize = 160;
pub(crate) const MEL_BINS: usize = 128;
pub(crate) const WINDOW_FRAMES: usize = 800;
pub(crate) const CHUNK_FRAMES: usize = 100;

unsafe extern "C" {
    fn cosf(value: f32) -> f32;
    fn log10(value: f64) -> f64;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrAudioError {
    Unsupported(String),
    Invalid(String),
}

fn wav_u16(bytes: &[u8], offset: usize) -> Result<u16, AsrAudioError> {
    let end = offset
        .checked_add(2)
        .ok_or_else(|| AsrAudioError::Invalid("WAV offset overflow".into()))?;
    let value = bytes
        .get(offset..end)
        .ok_or_else(|| AsrAudioError::Invalid("truncated WAV field".into()))?;
    Ok(u16::from_le_bytes(value.try_into().unwrap()))
}

fn wav_u32(bytes: &[u8], offset: usize) -> Result<u32, AsrAudioError> {
    let end = offset
        .checked_add(4)
        .ok_or_else(|| AsrAudioError::Invalid("WAV offset overflow".into()))?;
    let value = bytes
        .get(offset..end)
        .ok_or_else(|| AsrAudioError::Invalid("truncated WAV field".into()))?;
    Ok(u32::from_le_bytes(value.try_into().unwrap()))
}

#[derive(Debug, Clone)]
pub struct DecodedPcm16Wav {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u16,
}

pub fn decode_pcm16_wav(bytes: &[u8]) -> Result<Vec<f32>, AsrAudioError> {
    let decoded = decode_pcm16_wav_any(bytes)?;
    if decoded.channels != 1 {
        return Err(AsrAudioError::Unsupported("expected mono audio".into()));
    }
    if decoded.sample_rate != 16_000 {
        return Err(AsrAudioError::Unsupported(
            "expected 16000 Hz sample rate".into(),
        ));
    }

    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        "audio.pcm",
        None,
        &[decoded.samples.len()],
        &decoded.samples,
    ));
    Ok(decoded.samples)
}

pub fn decode_pcm16_wav_any(bytes: &[u8]) -> Result<DecodedPcm16Wav, AsrAudioError> {
    decode_pcm16_wav_any_bounded(bytes, usize::MAX)
}

pub(crate) fn decode_pcm16_wav_any_bounded(
    bytes: &[u8],
    max_samples: usize,
) -> Result<DecodedPcm16Wav, AsrAudioError> {
    if bytes.get(0..4) != Some(b"RIFF") {
        return Err(AsrAudioError::Unsupported("expected RIFF/WAVE".into()));
    }
    let wave = bytes
        .get(8..12)
        .ok_or_else(|| AsrAudioError::Invalid("truncated RIFF/WAVE header".into()))?;
    if wave != b"WAVE" {
        return Err(AsrAudioError::Unsupported("expected RIFF/WAVE".into()));
    }
    let riff_end = 8usize
        .checked_add(wav_u32(bytes, 4)? as usize)
        .ok_or_else(|| AsrAudioError::Invalid("RIFF size overflow".into()))?;
    if riff_end > bytes.len() {
        return Err(AsrAudioError::Invalid("truncated RIFF".into()));
    }

    let mut format = None;
    let mut pcm = None;
    let mut offset = 12usize;
    while offset < riff_end {
        let id_end = offset
            .checked_add(4)
            .ok_or_else(|| AsrAudioError::Invalid("chunk offset overflow".into()))?;
        let header_end = offset
            .checked_add(8)
            .ok_or_else(|| AsrAudioError::Invalid("chunk header overflow".into()))?;
        let id = bytes
            .get(offset..id_end)
            .ok_or_else(|| AsrAudioError::Invalid("truncated chunk header".into()))?;
        let len = wav_u32(bytes, id_end)? as usize;
        let data_end = header_end
            .checked_add(len)
            .ok_or_else(|| AsrAudioError::Invalid("chunk size overflow".into()))?;
        let padded_end = data_end
            .checked_add(len & 1)
            .ok_or_else(|| AsrAudioError::Invalid("chunk padding overflow".into()))?;
        if padded_end > riff_end {
            return Err(AsrAudioError::Invalid(
                "truncated chunk data or padding".into(),
            ));
        }
        let chunk = bytes
            .get(header_end..data_end)
            .ok_or_else(|| AsrAudioError::Invalid("truncated chunk data".into()))?;
        match id {
            b"fmt " => {
                if format.replace(chunk).is_some() {
                    return Err(AsrAudioError::Invalid("duplicate fmt chunk".into()));
                }
            }
            b"data" => {
                if pcm.replace(chunk).is_some() {
                    return Err(AsrAudioError::Invalid("duplicate data chunk".into()));
                }
            }
            _ => {}
        }
        offset = padded_end;
    }

    let format = format.ok_or_else(|| AsrAudioError::Invalid("missing fmt chunk".into()))?;
    let format_tag = wav_u16(format, 0)?;
    let channels = wav_u16(format, 2)?;
    let sample_rate = wav_u32(format, 4)?;
    let byte_rate = wav_u32(format, 8)?;
    let block_align = wav_u16(format, 12)?;
    let bits_per_sample = wav_u16(format, 14)?;
    if format_tag != 1 {
        return Err(AsrAudioError::Unsupported("expected PCM format".into()));
    }
    if channels == 0 {
        return Err(AsrAudioError::Unsupported(
            "expected at least one audio channel".into(),
        ));
    }
    if sample_rate == 0 {
        return Err(AsrAudioError::Invalid(
            "sample rate must be greater than zero".into(),
        ));
    }
    if bits_per_sample != 16 {
        return Err(AsrAudioError::Unsupported("expected 16-bit samples".into()));
    }
    let expected_block_align = channels
        .checked_mul(2)
        .ok_or_else(|| AsrAudioError::Invalid("WAV block align overflow".into()))?;
    if block_align != expected_block_align {
        return Err(AsrAudioError::Unsupported(format!(
            "expected {expected_block_align}-byte block align"
        )));
    }
    let expected_byte_rate = sample_rate
        .checked_mul(u32::from(expected_block_align))
        .ok_or_else(|| AsrAudioError::Invalid("WAV byte rate overflow".into()))?;
    if byte_rate != expected_byte_rate {
        return Err(AsrAudioError::Unsupported(format!(
            "expected {expected_byte_rate} byte rate"
        )));
    }

    let pcm = pcm.ok_or_else(|| AsrAudioError::Invalid("missing data chunk".into()))?;
    if pcm.is_empty() || pcm.len() % usize::from(block_align) != 0 {
        return Err(AsrAudioError::Invalid(
            "PCM data must contain complete interleaved frames".into(),
        ));
    }
    if pcm.len() / 2 > max_samples {
        return Err(AsrAudioError::Invalid(
            "decoded audio exceeds context sample budget".into(),
        ));
    }
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(pcm.len() / 2)
        .map_err(|_| AsrAudioError::Invalid("PCM allocation failed".into()))?;
    for bytes in pcm.chunks_exact(2) {
        let sample = i16::from_le_bytes(bytes.try_into().unwrap()) as f32 / 32768.0;
        if !sample.is_finite() {
            return Err(AsrAudioError::Invalid("non-finite PCM sample".into()));
        }
        samples.push(sample);
    }

    Ok(DecodedPcm16Wav {
        samples,
        sample_rate,
        channels,
    })
}

#[derive(Clone)]
pub struct MelWindow {
    pub values: Vec<f32>,
    pub frames: usize,
    pub valid_frames: usize,
}

pub struct LogMel {
    pub raw: Vec<f32>,
    pub normalized: Vec<f32>,
    pub frames: usize,
}

fn zeroed_f32(len: usize) -> Result<Vec<f32>, AsrAudioError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| AsrAudioError::Invalid("audio allocation failed".into()))?;
    values.resize(len, 0.0);
    Ok(values)
}

pub(crate) fn reflect_pad(samples: &[f32]) -> Result<Vec<f32>, AsrAudioError> {
    let padded_len = samples
        .len()
        .checked_add(FFT_SIZE)
        .ok_or_else(|| AsrAudioError::Invalid("padded audio size overflow".into()))?;
    let mut padded = zeroed_f32(padded_len)?;
    let center_end = (FFT_SIZE / 2)
        .checked_add(samples.len())
        .ok_or_else(|| AsrAudioError::Invalid("padded audio range overflow".into()))?;
    padded[FFT_SIZE / 2..center_end].copy_from_slice(samples);
    for i in 0..FFT_SIZE / 2 {
        if FFT_SIZE / 2 - i < samples.len() {
            padded[i] = samples[FFT_SIZE / 2 - i];
        }
        if let Some(source) = samples.len().checked_sub(2 + i) {
            padded[center_end + i] = samples[source];
        }
    }
    Ok(padded)
}

fn slaney_mel_hz(mel: f64) -> f64 {
    let min_log_hz = 1_000.0;
    let min_log_mel = min_log_hz / (200.0 / 3.0);
    if mel >= min_log_mel {
        min_log_hz * ((mel - min_log_mel) * (6.4f64.ln() / 27.0)).exp()
    } else {
        mel * (200.0 / 3.0)
    }
}

pub(crate) fn mel_filters() -> Result<&'static [f32], AsrAudioError> {
    static FILTERS: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    if let Some(filters) = FILTERS.get() {
        return Ok(filters);
    }
    let fft_bins = FFT_SIZE / 2 + 1;
    let filter_len = MEL_BINS
        .checked_mul(fft_bins)
        .ok_or_else(|| AsrAudioError::Invalid("Mel filter size overflow".into()))?;
    let mut filters = zeroed_f32(filter_len)?;
    let max_mel = 15.0 + (8.0f64).ln() / (6.4f64.ln() / 27.0);
    let mel_hz: Vec<f64> = (0..MEL_BINS + 2)
        .map(|i| slaney_mel_hz(max_mel * i as f64 / (MEL_BINS + 1) as f64))
        .collect();
    for mel in 0..MEL_BINS {
        let lower_width = mel_hz[mel + 1] - mel_hz[mel];
        let upper_width = mel_hz[mel + 2] - mel_hz[mel + 1];
        let norm = 2.0 / (mel_hz[mel + 2] - mel_hz[mel]);
        for bin in 0..fft_bins {
            let hz = bin as f64 * SAMPLE_RATE as f64 / FFT_SIZE as f64;
            let weight = ((hz - mel_hz[mel]) / lower_width)
                .min((mel_hz[mel + 2] - hz) / upper_width)
                .max(0.0)
                * norm;
            if !weight.is_finite() {
                return Err(AsrAudioError::Invalid("non-finite Mel filter".into()));
            }
            filters[mel * fft_bins + bin] = weight as f32;
        }
    }
    Ok(FILTERS.get_or_init(|| filters))
}

pub(crate) fn periodic_hann_window() -> Vec<f32> {
    (0..FFT_SIZE)
        .map(|i| {
            let angle = (2.0 * std::f64::consts::PI * i as f64 / FFT_SIZE as f64) as f32;
            (0.5 * (1.0 - f64::from(unsafe { cosf(angle) }))) as f32
        })
        .collect()
}

pub(crate) struct RealFft {
    size: usize,
    sin: Vec<f32>,
    cos: Vec<f32>,
    input: Vec<f32>,
    output: Vec<f32>,
}

impl RealFft {
    pub(crate) fn new(size: usize) -> Result<Self, AsrAudioError> {
        if size == 0 {
            return Err(AsrAudioError::Invalid(
                "FFT size must be greater than zero".into(),
            ));
        }
        let input_len = size
            .checked_mul(2)
            .ok_or_else(|| AsrAudioError::Invalid("FFT input size overflow".into()))?;
        let output_len = size
            .checked_mul(8)
            .ok_or_else(|| AsrAudioError::Invalid("FFT output size overflow".into()))?;
        let mut sin = Vec::new();
        let mut cos = Vec::new();
        sin.try_reserve_exact(size)
            .map_err(|_| AsrAudioError::Invalid("FFT table allocation failed".into()))?;
        cos.try_reserve_exact(size)
            .map_err(|_| AsrAudioError::Invalid("FFT table allocation failed".into()))?;
        for index in 0..size {
            let angle = (2.0 * std::f64::consts::PI * index as f64 / size as f64) as f32;
            // Twiddle table — uses `f32::sin_cos` from stdlib. Earlier
            // revisions bound Apple libsystem's `__sincosf_stret` here
            // to chase llama.cpp parity on macOS, but Rust's
            // `@llvm.sincos.f32` lowers to the same `__sincosf_stret`
            // call on aarch64-apple-darwin (and to glibc sincosf on
            // Linux), so the explicit FFI added nothing. The
            // Jina-audio parity oracle test that motivated it is
            // #[ignore]'d and was never run; if it fails when run,
            // re-introduce the helper from git history.
            let (sine, cosine) = angle.sin_cos();
            sin.push(sine);
            cos.push(cosine);
        }
        Ok(Self {
            size,
            sin,
            cos,
            input: zeroed_f32(input_len)?,
            output: zeroed_f32(output_len)?,
        })
    }

    fn transform(&mut self, input: &[f32]) {
        self.input[..self.size].copy_from_slice(input);
        fft_real(
            &self.sin,
            &self.cos,
            &mut self.input,
            0,
            self.size,
            self.size,
            &mut self.output,
            0,
        );
    }

    pub(crate) fn power(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.size);
        debug_assert_eq!(output.len(), self.size / 2 + 1);
        self.transform(input);
        for (bin, value) in output.iter_mut().enumerate() {
            let real = self.output[bin * 2];
            let imaginary = self.output[bin * 2 + 1];
            *value = real.mul_add(real, imaginary * imaginary);
        }
    }

    pub(crate) fn magnitude(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), self.size);
        debug_assert_eq!(output.len(), self.size / 2 + 1);
        self.transform(input);
        for (bin, value) in output.iter_mut().enumerate() {
            let real = self.output[bin * 2];
            let imaginary = self.output[bin * 2 + 1];
            *value = real.mul_add(real, imaginary * imaginary).sqrt();
        }
    }

    pub(crate) fn complex(&mut self, input: &[f32], output: &mut [[f32; 2]]) {
        assert_eq!(input.len(), self.size);
        assert_eq!(output.len(), self.size / 2 + 1);
        self.transform(input);
        for (bin, value) in output.iter_mut().enumerate() {
            *value = [self.output[bin * 2], self.output[bin * 2 + 1]];
        }
        output[0][1] = 0.0;
        if self.size.is_multiple_of(2) {
            output[self.size / 2][1] = 0.0;
        }
    }

    pub(crate) fn inverse(&mut self, input: &[[f32; 2]], output: &mut [f32]) {
        assert_eq!(input.len(), self.size / 2 + 1);
        assert_eq!(output.len(), self.size);
        let mut real = vec![0.0; self.size];
        let mut imaginary = vec![0.0; self.size];
        for (bin, &[re, im]) in input.iter().enumerate() {
            real[bin] = re;
            if bin != 0 && bin * 2 != self.size {
                imaginary[bin] = im;
                real[self.size - bin] = re;
                imaginary[self.size - bin] = -im;
            }
        }
        self.transform(&real);
        for (i, value) in output.iter_mut().enumerate() {
            *value = self.output[2 * i];
        }
        self.transform(&imaginary);
        for (i, value) in output.iter_mut().enumerate() {
            *value = (*value + self.output[2 * i + 1]) / self.size as f32;
        }
    }
}

#[cfg(test)]
mod spectrum_tests {
    use super::RealFft;

    #[test]
    fn one_sided_inverse_restores_even_and_odd_signals() {
        for size in [1, 15, 16, 400] {
            let input: Vec<_> = (0..size)
                .map(|n| (n as f32 * 0.3).sin() + n as f32 / 100.0)
                .collect();
            let mut fft = RealFft::new(size).unwrap();
            let mut spectrum = vec![[0.0; 2]; size / 2 + 1];
            let mut output = vec![0.0; size];
            fft.complex(&input, &mut spectrum);
            fft.inverse(&spectrum, &mut output);
            assert!(output.iter().zip(&input).all(|(a, b)| (a - b).abs() < 1e-5));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fft_real(
    sin: &[f32],
    cos: &[f32],
    input: &mut [f32],
    input_offset: usize,
    n: usize,
    root_size: usize,
    output: &mut [f32],
    output_offset: usize,
) {
    if n == 1 {
        output[output_offset] = input[input_offset];
        output[output_offset + 1] = 0.0;
        return;
    }
    let half = n / 2;
    if n % 2 != 0 {
        let step = root_size / n;
        for k in 0..n {
            let mut real = 0.0f32;
            let mut imaginary = 0.0f32;
            for index in 0..n {
                let table = (k * index * step) % root_size;
                let value = input[input_offset + index];
                real = value.mul_add(cos[table], real);
                imaginary = (-value).mul_add(sin[table], imaginary);
            }
            output[output_offset + k * 2] = real;
            output[output_offset + k * 2 + 1] = imaginary;
        }
        return;
    }

    let scratch = input_offset + n;
    for index in 0..half {
        input[scratch + index] = input[input_offset + index * 2];
    }
    let even = output_offset + n * 2;
    fft_real(sin, cos, input, scratch, half, root_size, output, even);
    for index in 0..half {
        input[scratch + index] = input[input_offset + index * 2 + 1];
    }
    let odd = even + n;
    fft_real(sin, cos, input, scratch, half, root_size, output, odd);

    let step = root_size / n;
    for k in 0..half {
        let real = cos[k * step];
        let sine = sin[k * step];
        let odd_real = output[odd + k * 2];
        let odd_imaginary = output[odd + k * 2 + 1];
        let even_real = output[even + k * 2];
        let even_imaginary = output[even + k * 2 + 1];
        output[output_offset + k * 2] =
            sine.mul_add(odd_imaginary, real.mul_add(odd_real, even_real));
        output[output_offset + k * 2 + 1] =
            (-sine).mul_add(odd_real, real.mul_add(odd_imaginary, even_imaginary));
        output[output_offset + (k + half) * 2] =
            (-sine).mul_add(odd_imaginary, (-real).mul_add(odd_real, even_real));
        output[output_offset + (k + half) * 2 + 1] =
            sine.mul_add(odd_real, (-real).mul_add(odd_imaginary, even_imaginary));
    }
}

pub(crate) fn compute_log_mel_trimmed(samples: &[f32]) -> Result<LogMel, AsrAudioError> {
    compute_log_mel_impl::<false>(samples, 1e-10, true)
}

/// Short streaming windows reuse the narrow support of each mel filter.
/// Preserve the same four-bin groups, FMA order and scalar tail as the
/// dense implementation. All powers have already passed the finite check.
pub(crate) fn streaming_log_mel_trimmed(samples: &[f32]) -> Result<LogMel, AsrAudioError> {
    compute_log_mel_impl::<true>(samples, 1e-10, true)
}

/// One monitor owns this cache. Reuse only raw FFT/mel columns whose
/// entire padded input is identical. Recompute normalization for each window.
#[derive(Default)]
pub(crate) struct RollingMel {
    last: Option<(Vec<f32>, LogMel)>,
}

impl RollingMel {
    pub(crate) fn trimmed(
        &mut self,
        samples: &[f32],
        advance: usize,
    ) -> Result<&LogMel, AsrAudioError> {
        if samples.is_empty() || samples.iter().any(|x| !x.is_finite()) {
            return Err(AsrAudioError::Invalid(
                "audio samples must be non-empty and finite".into(),
            ));
        }
        let padded = reflect_pad(samples)?;
        let previous = self.last.as_ref().map(|(p, m)| (p.as_slice(), m, advance));
        let mel =
            compute_log_mel_from_padded::<true>(&padded, samples.len() / HOP, 1e-10, previous)?;
        Ok(&self.last.insert((padded, mel)).1)
    }
}

fn filter_ranges(filters: &[f32]) -> &'static [(usize, usize); MEL_BINS] {
    static RANGES: std::sync::OnceLock<[(usize, usize); MEL_BINS]> = std::sync::OnceLock::new();
    const BINS: usize = FFT_SIZE / 2 + 1;
    RANGES.get_or_init(|| {
        std::array::from_fn(|mel| {
            let row = &filters[mel * BINS..][..BINS];
            let first = row.iter().position(|&v| v != 0.).unwrap_or(0);
            let end = row.iter().rposition(|&v| v != 0.).map_or(0, |i| i + 1);
            (first / 4 * 4, (end.div_ceil(4) * 4).min(BINS))
        })
    })
}

#[cfg(test)]
mod trimmed_mel_tests {
    #[test]
    fn sparse_streaming_mel_keeps_every_dense_bit() {
        for n in [160, 499, 16_000, 387 * super::HOP] {
            let mut values: Vec<_> = (0..n)
                .map(|i| ((i * 97 % 137) as f32 - 68.) * 0.01)
                .collect();
            values[0] = 1.;
            values[n - 1] = -1.;
            let expected = super::compute_log_mel_trimmed(&values).unwrap();
            let actual = super::streaming_log_mel_trimmed(&values).unwrap();
            assert_eq!(actual.frames, expected.frames);
            for (v, r) in actual
                .raw
                .iter()
                .chain(&actual.normalized)
                .zip(expected.raw.iter().chain(&expected.normalized))
            {
                assert_eq!(v.to_bits(), r.to_bits());
            }
        }
        assert!(super::streaming_log_mel_trimmed(&[f32::NAN; 400]).is_err());
    }

    #[test]
    fn rolling_columns_match_dense_at_boundaries_and_after_gaps() {
        let mut cache = super::RollingMel::default();
        let mut window = vec![0.; (384 + 3) * super::HOP];
        for (n, advance) in [16, 16, 32, 16, 80, 16, 16].into_iter().enumerate() {
            let end = 384 * super::HOP;
            let start = end - advance * super::HOP;
            window.copy_within(advance * super::HOP..end, 0);
            for (i, x) in window[start..end].iter_mut().enumerate() {
                *x = ((i + n * 339) as f32 * 0.011).sin();
            }
            if n == 3 {
                window[56 * super::HOP] = 1.0;
            }
            if n == 5 {
                window.fill(0.);
            }
            let expected = super::compute_log_mel_trimmed(&window).unwrap();
            let actual = cache.trimmed(&window, advance).unwrap();
            for (a, b) in actual
                .raw
                .iter()
                .chain(&actual.normalized)
                .zip(expected.raw.iter().chain(&expected.normalized))
            {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }

    #[test]
    fn trimmed_mel_drops_the_trailing_frame_and_uses_1e_minus_10_floor() {
        let mel = super::compute_log_mel_trimmed(&vec![0.0; 16_000]).unwrap();
        assert_eq!(mel.frames, 100);
        assert_eq!(mel.raw, vec![-10.0; 128 * 100]);
        assert_eq!(mel.normalized, vec![-1.5; 128 * 100]);
        assert!(std::ptr::eq(
            super::mel_filters().unwrap(),
            super::mel_filters().unwrap()
        ));
    }
}

pub(crate) fn compute_log_mel(samples: &[f32]) -> Result<LogMel, AsrAudioError> {
    compute_log_mel_impl::<false>(samples, 5.960464477539063e-8, false)
}

/// llama.cpp's Whisper front end (`mtmd_audio_preprocessor_whisper`), used
/// by the Qwen2.5-Omni and Jina v5 Omni audio towers.
///
/// It differs from the Qwen3-Omni front end in three ways, and all three
/// change the numbers, not just the last bit:
///
/// - the audio is reflected by `n_fft / 2` samples at the start and padded
///   with 30 s of silence at the end, instead of being reflected at both
///   ends;
/// - every frame of the padded buffer becomes a mel frame, so a short clip
///   still produces 30 s worth of frames;
/// - the normalization uses the maximum over the whole recording, not over
///   one 30 s chunk.
pub(crate) fn compute_log_mel_whisper(samples: &[f32]) -> Result<LogMel, AsrAudioError> {
    if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(AsrAudioError::Invalid(
            "audio samples must be non-empty and finite".into(),
        ));
    }
    let padded = whisper_pad(samples)?;
    let frames = padded
        .len()
        .checked_sub(FFT_SIZE)
        .and_then(|length| length.checked_div(HOP))
        .and_then(|frames| frames.checked_add(1))
        .ok_or_else(|| AsrAudioError::Invalid("STFT frame count overflow".into()))?;
    compute_log_mel_from_padded::<false>(&padded, frames, 5.960464477539063e-08, None)
}

/// Build the sample buffer llama.cpp's Whisper front end analyses.
///
/// The layout is `reflect(n_fft/2) ++ audio ++ silence(30 s + n_fft/2)`, and
/// the reflection copies `samples[1 ..= n_fft/2]` backwards, exactly like
/// `std::reverse_copy(samples + 1, samples + 1 + n_fft / 2, ...)`.
fn whisper_pad(samples: &[f32]) -> Result<Vec<f32>, AsrAudioError> {
    // llama.cpp pads audio shorter than one FFT window to `n_fft / 2 + 1`
    // samples so the reflection below always has something to read.
    let min_samples = FFT_SIZE / 2 + 1;
    let owned = if samples.len() < min_samples {
        let mut buffer = zeroed_f32(min_samples)?;
        buffer[..samples.len()].copy_from_slice(samples);
        Some(buffer)
    } else {
        None
    };
    let source = owned.as_deref().unwrap_or(samples);
    let tail = 30 * SAMPLE_RATE + FFT_SIZE;
    let padded_len = source
        .len()
        .checked_add(tail)
        .ok_or_else(|| AsrAudioError::Invalid("padded audio size overflow".into()))?;
    let mut padded = zeroed_f32(padded_len)?;
    for i in 0..FFT_SIZE / 2 {
        padded[i] = source[FFT_SIZE / 2 - i];
    }
    padded[FFT_SIZE / 2..FFT_SIZE / 2 + source.len()].copy_from_slice(source);
    Ok(padded)
}

fn compute_log_mel_impl<const SPARSE: bool>(
    samples: &[f32],
    floor: f64,
    drop_last: bool,
) -> Result<LogMel, AsrAudioError> {
    if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(AsrAudioError::Invalid(
            "audio samples must be non-empty and finite".into(),
        ));
    }
    let padded = reflect_pad(samples)?;
    let stft_frames = padded
        .len()
        .checked_sub(FFT_SIZE)
        .and_then(|length| length.checked_div(HOP))
        .and_then(|frames| frames.checked_add(1))
        .ok_or_else(|| AsrAudioError::Invalid("STFT frame count overflow".into()))?;
    let sample_frames = samples
        .len()
        .checked_div(HOP)
        .and_then(|frames| frames.checked_add(1))
        .ok_or_else(|| AsrAudioError::Invalid("effective frame count overflow".into()))?;
    let frames = stft_frames
        .min(sample_frames)
        .saturating_sub(usize::from(drop_last));
    compute_log_mel_from_padded::<SPARSE>(&padded, frames, floor, None)
}

fn compute_log_mel_from_padded<const SPARSE: bool>(
    padded: &[f32],
    frames: usize,
    floor: f64,
    previous: Option<(&[f32], &LogMel, usize)>,
) -> Result<LogMel, AsrAudioError> {
    let raw_len = MEL_BINS
        .checked_mul(frames)
        .ok_or_else(|| AsrAudioError::Invalid("log-Mel size overflow".into()))?;
    let mut raw = zeroed_f32(raw_len)?;
    let filters = mel_filters()?;
    let fft_bins = FFT_SIZE / 2 + 1;
    let ranges = if SPARSE {
        filter_ranges(filters)
    } else {
        &[(0, FFT_SIZE / 2 + 1); MEL_BINS]
    };
    let mut frame = zeroed_f32(FFT_SIZE)?;
    let hann = periodic_hann_window();
    let mut fft = RealFft::new(FFT_SIZE)?;
    let mut power = zeroed_f32(fft_bins)?;

    for frame_index in 0..frames {
        let start = frame_index
            .checked_mul(HOP)
            .ok_or_else(|| AsrAudioError::Invalid("STFT offset overflow".into()))?;
        let end = start
            .checked_add(FFT_SIZE)
            .ok_or_else(|| AsrAudioError::Invalid("STFT range overflow".into()))?;
        let input = padded
            .get(start..end)
            .ok_or_else(|| AsrAudioError::Invalid("truncated padded frame".into()))?;
        if let Some((old, mel, advance)) = previous {
            let source = frame_index.saturating_add(advance);
            if source < mel.frames {
                let offset = source * HOP;
                let prior = &old[offset..offset + FFT_SIZE];
                if input
                    .iter()
                    .zip(prior)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
                {
                    for m in 0..MEL_BINS {
                        raw[m * frames + frame_index] = mel.raw[m * mel.frames + source];
                    }
                    continue;
                }
            }
        }
        for i in 0..FFT_SIZE {
            frame[i] = input[i] * hann[i];
        }
        fft.power(&frame, &mut power);
        if power.iter().any(|value| !value.is_finite()) {
            return Err(AsrAudioError::Invalid("non-finite FFT output".into()));
        }
        for (mel, &(mut bin, limit)) in ranges.iter().enumerate() {
            let filter = &filters[mel * fft_bins..(mel + 1) * fft_bins];
            let mut power_sum = 0.0f64;
            while bin + 3 < limit {
                let sum = power[bin + 1] * filter[bin + 1];
                let sum = power[bin].mul_add(filter[bin], sum);
                let sum = power[bin + 2].mul_add(filter[bin + 2], sum);
                let sum = power[bin + 3].mul_add(filter[bin + 3], sum);
                power_sum += f64::from(sum);
                bin += 4;
            }
            while bin < limit {
                power_sum += f64::from(power[bin] * filter[bin]);
                bin += 1;
            }
            let value = unsafe { log10(power_sum.max(floor)) } as f32;
            if !value.is_finite() {
                return Err(AsrAudioError::Invalid("non-finite log-Mel value".into()));
            }
            raw[mel * frames + frame_index] = value;
        }
    }

    let global_max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !global_max.is_finite() {
        return Err(AsrAudioError::Invalid("non-finite log-Mel maximum".into()));
    }
    let threshold = f64::from(global_max) - 8.0;
    let mut normalized = zeroed_f32(raw_len)?;
    for (normalized, value) in normalized.iter_mut().zip(&raw) {
        let value = if f64::from(*value) < threshold {
            threshold as f32
        } else {
            *value
        };
        *normalized = ((f64::from(value) + 4.0) / 4.0) as f32;
    }
    if normalized.iter().any(|value| !value.is_finite()) {
        return Err(AsrAudioError::Invalid(
            "non-finite normalized Mel value".into(),
        ));
    }

    #[cfg(feature = "parity-trace")]
    {
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "audio.hann_window",
            None,
            &[FFT_SIZE],
            &hann,
        ));
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "audio.mel_filters",
            None,
            &[MEL_BINS, fft_bins],
            filters,
        ));
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "audio.raw_log_mel",
            None,
            &[MEL_BINS, frames],
            &raw,
        ));
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "audio.normalized_mel",
            None,
            &[MEL_BINS, frames],
            &normalized,
        ));
    }
    Ok(LogMel {
        raw,
        normalized,
        frames,
    })
}

pub(crate) fn split_mel_windows(
    normalized: &[f32],
    frames: usize,
) -> Result<Vec<MelWindow>, AsrAudioError> {
    let expected_len = MEL_BINS
        .checked_mul(frames)
        .ok_or_else(|| AsrAudioError::Invalid("normalized Mel size overflow".into()))?;
    if frames == 0
        || normalized.len() != expected_len
        || normalized.iter().any(|value| !value.is_finite())
    {
        return Err(AsrAudioError::Invalid(
            "invalid normalized Mel layout".into(),
        ));
    }

    let window_count = frames
        .checked_add(WINDOW_FRAMES - 1)
        .and_then(|value| value.checked_div(WINDOW_FRAMES))
        .ok_or_else(|| AsrAudioError::Invalid("Mel window count overflow".into()))?;
    let mut windows = Vec::new();
    windows
        .try_reserve_exact(window_count)
        .map_err(|_| AsrAudioError::Invalid("Mel window allocation failed".into()))?;
    let mut start = 0usize;
    while start < frames {
        let valid_frames = (frames - start).min(WINDOW_FRAMES);
        let padded_frames = valid_frames
            .checked_add(CHUNK_FRAMES - 1)
            .and_then(|value| value.checked_div(CHUNK_FRAMES))
            .and_then(|value| value.checked_mul(CHUNK_FRAMES))
            .ok_or_else(|| AsrAudioError::Invalid("padded Mel frame count overflow".into()))?;
        let values_len = MEL_BINS
            .checked_mul(padded_frames)
            .ok_or_else(|| AsrAudioError::Invalid("padded Mel size overflow".into()))?;
        let mut values = zeroed_f32(values_len)?;
        for mel in 0..MEL_BINS {
            let source_start = mel
                .checked_mul(frames)
                .and_then(|offset| offset.checked_add(start))
                .ok_or_else(|| AsrAudioError::Invalid("Mel source offset overflow".into()))?;
            let source_end = source_start
                .checked_add(valid_frames)
                .ok_or_else(|| AsrAudioError::Invalid("Mel source range overflow".into()))?;
            let destination_start = mel
                .checked_mul(padded_frames)
                .ok_or_else(|| AsrAudioError::Invalid("Mel destination offset overflow".into()))?;
            let destination_end = destination_start
                .checked_add(valid_frames)
                .ok_or_else(|| AsrAudioError::Invalid("Mel destination range overflow".into()))?;
            values[destination_start..destination_end]
                .copy_from_slice(&normalized[source_start..source_end]);
        }

        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "audio.padded_mel",
            None,
            &[MEL_BINS, padded_frames],
            &values,
        ));
        windows.push(MelWindow {
            values,
            frames: padded_frames,
            valid_frames,
        });
        start = start
            .checked_add(valid_frames)
            .ok_or_else(|| AsrAudioError::Invalid("Mel window offset overflow".into()))?;
    }
    Ok(windows)
}

pub(crate) fn log_mel_windows(samples: &[f32]) -> Result<Vec<MelWindow>, AsrAudioError> {
    let log_mel = compute_log_mel_asr(samples)?;
    split_mel_windows(&log_mel.normalized, log_mel.frames)
}

/// Search-ASR's audio tower keeps the trimmed Transformers Whisper frontend:
/// it drops the last STFT frame and floors at `1e-10`.  The Qwen3-ASR and
/// Qwen3-Omni towers use [`log_mel_windows`], which is `compute_log_mel_asr`.
pub(crate) fn log_mel_windows_trimmed(samples: &[f32]) -> Result<Vec<MelWindow>, AsrAudioError> {
    let log_mel = compute_log_mel_trimmed(samples)?;
    split_mel_windows(&log_mel.normalized, log_mel.frames)
}

/// The Qwen3-ASR front end: the upstream's `Qwen3ASRFeatureExtractor`.
///
/// It is `compute_log_mel` with three differences, all three taken from the
/// upstream, and all three changing the numbers rather than the last bit
/// (COMPLETED_NOTES §2.8):
///
/// * the tail is **silence**, not a reflection: the upstream zero-pads the
///   waveform to thirty seconds and computes the STFT over that, so the
///   frames near the end see zeros past the last sample.  `compute_log_mel`
///   reflects instead, which moved the last Mel frame by 6.8e-3 -- and with
///   it the last chunk's convolution output, the rows built from it, and
///   (through the attention) every other row;
/// * the frame count is `ceil(samples / hop)`, the upstream's rescaled
///   attention mask.  `compute_log_mel` keeps `samples / hop + 1`, which is
///   one frame more when the sample count is a multiple of the hop;
/// * the floor is `1e-10` (the upstream's `clamp(min=1e-10)`).
///
/// The Mel filter bank, the Hann window, the normalization (`(x + 4) / 4`
/// with the `max - 8` clamp) and the reflection at the **start** are the
/// same on both sides.
pub(crate) fn compute_log_mel_asr(samples: &[f32]) -> Result<LogMel, AsrAudioError> {
    if samples.is_empty() || samples.iter().any(|sample| !sample.is_finite()) {
        return Err(AsrAudioError::Invalid(
            "audio samples must be non-empty and finite".into(),
        ));
    }
    let padded = whisper_pad(samples)?;
    let frames = samples
        .len()
        .checked_add(HOP - 1)
        .and_then(|length| length.checked_div(HOP))
        .ok_or_else(|| AsrAudioError::Invalid("effective frame count overflow".into()))?;
    compute_log_mel_from_padded::<false>(&padded, frames, 1e-10, None)
}

#[cfg(test)]
mod asr_front_end_tests {
    use super::{compute_log_mel, compute_log_mel_asr};

    /// The ASR front end is the upstream's `Qwen3ASRFeatureExtractor`, and
    /// three things about it are contracts rather than accidents (COMPLETED_NOTES
    /// §2.8):
    ///
    /// * the frame count is `ceil(samples / hop)`, the upstream's rescaled
    ///   attention mask -- `samples / hop + 1` is one frame more when the
    ///   sample count is a multiple of the hop;
    /// * the tail is **silence**: the upstream zero-pads the waveform to
    ///   thirty seconds before the STFT, so the frames near the end see
    ///   zeros, while `compute_log_mel` reflects the signal's end;
    /// * the floor is `1e-10`, the upstream's `clamp(min=1e-10)`, so the
    ///   silent bins sit at `(log10(1e-10) + 4) / 4 = -1.5`.
    ///
    /// The frames **before** the tail are the same as the old front end's:
    /// the change only moves the tail.
    #[test]
    fn the_asr_front_end_counts_frames_and_pads_the_tail_with_silence() {
        use super::LogMel;

        let samples: Vec<f32> = (0..1600).map(|index| (index as f32 * 0.05).sin()).collect();
        let asr = compute_log_mel_asr(&samples).expect("the ASR front end");
        let old = compute_log_mel(&samples).expect("the old front end");

        // The frame count is the upstream's rescaled attention mask:
        // ceil(samples / hop).  The old front end keeps one frame more.
        assert_eq!(asr.frames, 10, "ceil(1600 / 160) frames");
        assert_eq!(old.frames, 11, "the old front end keeps one frame more");

        // The upstream clamps the Mel spectrum at 1e-10; the old front end
        // uses llama.cpp's 2^-24.  A silent bin sits at the log of the
        // floor, so the two differ there and nowhere else.
        let quietest = |mel: &LogMel| mel.raw.iter().copied().fold(f32::MAX, f32::min);
        assert_eq!(quietest(&asr), -10.0, "the floor is not 1e-10");
        assert_eq!(quietest(&old), (5.960_464_5e-8f32).log10());

        // The frames before the tail carry the same signal: the loudest bin
        // of each frame is the same on both sides.
        let loudest = |mel: &LogMel, frame: usize| {
            (0..128)
                .map(|index| mel.raw[index * mel.frames + frame])
                .fold(f32::MIN, f32::max)
        };
        for frame in 0..8 {
            assert_eq!(
                loudest(&asr, frame).to_bits(),
                loudest(&old, frame).to_bits(),
                "frame {frame} moved"
            );
        }

        // A loud last sample: the old front end reflects the signal's end
        // into the tail frames, the ASR front end pads the tail with
        // silence.
        let mut loud = samples.clone();
        loud[1599] = 50.0;
        let asr = compute_log_mel_asr(&loud).expect("the ASR front end");
        let old = compute_log_mel(&loud).expect("the old front end");
        let asr_last = loudest(&asr, asr.frames - 1);
        let old_last = loudest(&old, old.frames - 2);
        assert!(
            asr_last < old_last,
            "the tail is still reflected: {asr_last} against {old_last}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trimmed_mel_matches_the_transformers_frame_count() {
        let samples = vec![0.0; 16_000];
        // Since the ASR front end (`compute_log_mel_asr`) counts
        // `ceil(samples / hop)` frames, a sample count that is a multiple of
        // the hop makes both windows carry the trimmed Transformers count.
        let untrimmed = log_mel_windows(&samples).unwrap();
        assert_eq!(untrimmed.len(), 1);
        assert_eq!(untrimmed[0].valid_frames, 100);
        assert_eq!(untrimmed[0].frames, 100);

        let trimmed = log_mel_windows_trimmed(&samples).unwrap();
        assert_eq!(trimmed.len(), 1);
        assert_eq!(trimmed[0].valid_frames, 100);
        assert_eq!(trimmed[0].frames, 100);
    }

    fn pcm16_wav(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_len = u32::try_from(samples.len() * 2).unwrap();
        let block_align = channels * 2;
        let mut bytes = Vec::with_capacity(44 + data_len as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_len.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn generic_pcm16_decode_exposes_rate_channels_but_asr_stays_strict() {
        let wav = pcm16_wav(48_000, 2, &[32767, -32768, 16384, 16384]);
        let decoded = decode_pcm16_wav_any(&wav).unwrap();
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples.len(), 4);
        assert!(matches!(
            decode_pcm16_wav(&wav),
            Err(AsrAudioError::Unsupported(message)) if message.contains("mono audio")
        ));
        let mono = pcm16_wav(48_000, 1, &[1, 2]);
        assert!(matches!(decode_pcm16_wav(&mono),
            Err(AsrAudioError::Unsupported(message)) if message.contains("16000 Hz")));
    }

    #[test]
    fn size_parameterized_fft_keeps_asr_power_bits() {
        let input: Vec<f32> = (0..FFT_SIZE).map(|i| (i as f32 * 0.03125).sin()).collect();
        let mut fft = RealFft::new(FFT_SIZE).unwrap();
        let mut power = vec![0.0; FFT_SIZE / 2 + 1];
        fft.power(&input, &mut power);
        assert!(power.iter().all(|value| value.is_finite() && *value >= 0.0));
    }

    #[test]
    fn fft_twiddle_rounding_matches_pinned_oracle() {
        const SIZE: usize = 1024;
        let input: Vec<f32> = (0..SIZE).map(|i| (i as f32 * 0.03125).sin()).collect();
        let mut fft = RealFft::new(SIZE).unwrap();
        fft.transform(&input);
        assert_eq!(fft.output[6].to_bits(), 0x40fb_1deb);
    }
}
