//! MiniCPM-o 4.5 ships the symmetric Step-Audio2 HiFT. As in
//! minicpmo-utils 1.0.6, keep eight mel frames, their excitation and PCM.
use super::*;
use crate::models::sophon_realtime::hift::{
    leaky, reflect_left_one, snake, source_spectrum, waveform,
};
use crate::ops::{nn, vec_add_into};

#[cfg(feature = "vulkan")]
mod device;

const HOP: usize = 480;
const HARMONICS: usize = 9;
const OVERLAP: usize = 8;
const TAIL: usize = OVERLAP * HOP;

pub(super) struct Vocoder {
    mel: Vec<f32>,
    source: Vec<f32>,
    speech: Vec<f32>,
    random: Noise,
    #[cfg(feature = "vulkan")]
    device: Option<device::Residuals>,
    pub(super) finished: bool,
}

impl Vocoder {
    pub(super) fn new(seed: u64) -> Self {
        Self {
            mel: vec![],
            source: vec![],
            speech: vec![],
            random: Noise::new(seed.wrapping_add(1)),
            #[cfg(feature = "vulkan")]
            device: None,
            finished: false,
        }
    }

    pub(super) fn push(
        &mut self,
        model: &Speech,
        new: &[f32],
        last: bool,
        cancel: &dyn Fn() -> bool,
        emit: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let noise = self
            .random
            .normal((self.mel.len() + new.len()) / MEL * HOP * HARMONICS);
        let pcm = self.chunk(model, new, last, &noise, cancel)?;
        check_cancel(cancel)?;
        if !pcm.is_empty() {
            emit(&pcm)?
        }
        Ok(())
    }

    pub(super) fn chunk(
        &mut self,
        model: &Speech,
        new: &[f32],
        last: bool,
        noise: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        self.finished = last;
        if new.is_empty() {
            return Ok(if last {
                std::mem::take(&mut self.speech)
            } else {
                vec![]
            });
        }
        self.mel.extend_from_slice(new);
        let frames = self.mel.len() / MEL;
        if (!last && frames < OVERLAP) || noise.len() != frames * HOP * HARMONICS {
            return Err("Invalid MiniCPM-o vocoder window".into());
        }
        let decoder = model.net(&model.hift);
        let mel = channels(&self.mel);
        let f0 = decoder.pitch(&mel, frames)?;
        let mut source = decoder.excitation(&f0, noise)?;
        source[..self.source.len()].copy_from_slice(&self.source);
        let mut pcm = decoder.wave(self, &mel, &source, cancel)?;
        let first = self.speech.is_empty();
        // Symmetric Hamming window, with the previous tail fading out.
        let window = |i: usize| {
            0.54 - 0.46 * (std::f32::consts::TAU * i as f32 / (2 * TAIL - 1) as f32).cos()
        };
        for (i, (&prev, sample)) in self.speech.iter().zip(&mut pcm).enumerate() {
            *sample = *sample * window(i) + prev * window(TAIL + i);
        }
        if !last {
            self.mel.drain(..(frames - OVERLAP) * MEL);
            self.source = source.split_off(source.len() - TAIL);
            self.speech = pcm.split_off(pcm.len() - TAIL);
            if first {
                pcm.resize(pcm.len() + TAIL, 0.);
                pcm.rotate_right(TAIL);
            }
        }
        Ok(pcm)
    }
}

fn channels(mel: &[f32]) -> Vec<f32> {
    (0..MEL)
        .flat_map(|c| mel.chunks_exact(MEL).map(move |frame| frame[c]))
        .collect()
}

fn advance(f: f32, phase: &mut [f64; HARMONICS]) {
    for (h, value) in phase.iter_mut().enumerate() {
        *value += f64::from((f * (h + 1) as f32 / SAMPLE_RATE as f32).rem_euclid(1.));
    }
}

impl Encoder<'_> {
    fn filter(
        &self,
        name: &str,
        x: &[f32],
        shape: [usize; 3],
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Result<Vec<f32>> {
        let [out, input, kernel] = shape;
        let weights = self.param(
            &format!("{name}.weight"),
            &[kernel as u64, input as u64, out as u64],
        )?;
        let bias = self.param(&format!("{name}.bias"), &[out as u64])?;
        if stride != 1 || kernel == 1 {
            return nn::conv1d(
                self.pool,
                x,
                [input, x.len() / input],
                &weights,
                shape,
                Some(&bias),
                stride,
                pad,
                dilation,
                1,
            )
            .map(|x| x.0);
        }
        // The symmetric HiFT residuals share one time axis. Each tap
        // multiplies a contiguous span, including in the dilated branches.
        debug_assert_eq!(2 * pad, (kernel - 1) * dilation);
        let frames = x.len() / input;
        let mut y = vec![0.; out * frames];
        let jobs = std::sync::Mutex::new(y.chunks_exact_mut(frames).enumerate());
        self.pool.compute(|_, _| loop {
            let Some((i, row)) = jobs.lock().unwrap().next() else {
                break;
            };
            row.fill(bias[i]);
            let taps = &weights[i * input * kernel..][..input * kernel];
            for (src, channel) in x.chunks_exact(frames).zip(taps.chunks_exact(kernel)) {
                for (k, &w) in channel.iter().enumerate() {
                    let offset = k * dilation;
                    let n = frames.saturating_sub(offset.abs_diff(pad));
                    if n != 0 {
                        let from = offset.saturating_sub(pad);
                        let to = pad.saturating_sub(offset);
                        crate::ops::vec_scaled_add_inplace(
                            w,
                            &src[from..from + n],
                            &mut row[to..to + n],
                        );
                    }
                }
            }
        });
        Ok(y)
    }

    fn pitch(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>> {
        let mut x = mel.to_vec();
        for i in 0..5 {
            x = self.filter(
                &format!("f0_predictor.condnet.{}", 2 * i),
                &x,
                [512, if i == 0 { MEL } else { 512 }, 3],
                1,
                1,
                1,
            )?;
            for v in &mut x {
                if *v < 0. {
                    *v = v.exp_m1()
                }
            }
        }
        let weight = self.param("f0_predictor.classifier.weight", &[512, 1])?;
        let mut pitch = vec![0.; frames];
        for (row, &w) in x.chunks_exact(frames).zip(&weight) {
            crate::ops::vec_scaled_add_inplace(w, row, &mut pitch);
        }
        let bias = self.param("f0_predictor.classifier.bias", &[1])?[0];
        for v in &mut pitch {
            *v = (*v + bias).abs()
        }
        Ok(pitch)
    }

    fn excitation(&self, f0: &[f32], noise: &[f32]) -> Result<Vec<f32>> {
        let weights = self.param("m_source.l_linear.weight", &[9, 1])?;
        let bias = self.param("m_source.l_linear.bias", &[1])?[0];
        let mut phase = [0.; HARMONICS];
        let mut phases = Vec::with_capacity(f0.len());
        for &f in f0 {
            advance(f, &mut phase);
            phases.push(phase.map(|p| p as f32 * std::f32::consts::TAU * HOP as f32));
        }
        let mut source = Vec::with_capacity(f0.len() * HOP);
        for (i, random) in noise.chunks_exact(HARMONICS).enumerate() {
            // Linear upsampling with align_corners=False.
            let pos = ((i as f32 + 0.5) / HOP as f32 - 0.5).max(0.);
            let left = pos as usize;
            let right = (left + 1).min(phases.len() - 1);
            let alpha = pos - left as f32;
            let voiced = f0[i / HOP] > 10.;
            let amp = if voiced { 0.003 } else { 0.1 / 3. };
            let mut value = bias;
            for h in 0..HARMONICS {
                let angle = phases[left][h] * (1. - alpha) + phases[right][h] * alpha;
                let sine = if voiced { 0.1 * angle.sin() } else { 0. };
                value += weights[h] * (sine + amp * random[h]);
            }
            source.push(value.tanh());
        }
        Ok(source)
    }

    fn resblock(
        &self,
        name: &str,
        mut x: Vec<f32>,
        channels: usize,
        kernel: usize,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let n = x.len() / channels;
        for (i, dilation) in [1, 3, 5].into_iter().enumerate() {
            check_cancel(cancel)?;
            let mut y = x.clone();
            for (part, d) in [(1, dilation), (2, 1)] {
                let alpha = self.param(
                    &format!("{name}.activations{part}.{i}.alpha"),
                    &[channels as u64],
                )?;
                snake(&mut y, n, &alpha)?;
                y = self.filter(
                    &format!("{name}.convs{part}.{i}"),
                    &y,
                    [channels, channels, kernel],
                    1,
                    d * (kernel - 1) / 2,
                    d,
                )?;
            }
            vec_add_into(&y, &mut x);
        }
        Ok(x)
    }

    fn wave(
        &self,
        _vocoder: &mut Vocoder,
        mel: &[f32],
        source: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let (spectrum, _) = source_spectrum(source)?;
        let mut x = self.filter("conv_pre", mel, [512, MEL, 7], 1, 3, 1)?;
        for (stage, (rate, kernel, down, source_kernel)) in
            [(8, 16, 15, 7), (5, 11, 3, 7), (3, 7, 1, 11)]
                .into_iter()
                .enumerate()
        {
            check_cancel(cancel)?;
            let channels = 256 >> stage;
            let width = x.len() / (2 * channels);
            leaky(&mut x, 0.1);
            let weights = self.param(
                &format!("ups.{stage}.weight"),
                &[kernel as u64, channels as u64, (channels * 2) as u64],
            )?;
            let bias = self.param(&format!("ups.{stage}.bias"), &[channels as u64])?;
            let phases =
                nn::transpose_phases(&weights, channels * 2, channels, [1, kernel], [1, rate]);
            x = nn::conv_transpose2d_phases(
                self.pool,
                &x,
                [channels * 2, 1, width],
                &phases,
                channels * 2,
                channels,
                Some(&bias),
                [1, kernel],
                [1, rate],
                [0, (kernel - rate) / 2],
            )?
            .0;
            if stage == 2 {
                x = reflect_left_one(&x, channels, x.len() / channels)?;
            }
            let s = self.filter(
                &format!("source_downs.{stage}"),
                &spectrum,
                [channels, 18, if down == 1 { 1 } else { 2 * down }],
                down,
                down / 2,
                1,
            )?;
            #[cfg(feature = "vulkan")]
            if let Some(output) = _vocoder.stage(self.source, stage, &x, &s, cancel)? {
                x = output;
                continue;
            }
            let s = self.resblock(
                &format!("source_resblocks.{stage}"),
                s,
                channels,
                source_kernel,
                cancel,
            )?;
            if x.len() != s.len() {
                return Err("MiniCPM-o vocoder source length mismatch".into());
            }
            vec_add_into(&s, &mut x);
            let mut sum = vec![0.; x.len()];
            for (j, k) in [3, 7, 11].into_iter().enumerate() {
                let residual = self.resblock(
                    &format!("resblocks.{}", stage * 3 + j),
                    x.clone(),
                    channels,
                    k,
                    cancel,
                )?;
                vec_add_into(&residual, &mut sum);
            }
            for v in &mut sum {
                *v /= 3.;
            }
            x = sum;
        }
        leaky(&mut x, 0.01);
        let spec = self.filter("conv_post", &x, [18, 64, 7], 1, 3, 1)?;
        let mut pcm = waveform(&spec, spec.len() / 18)?;
        if pcm.len() != source.len() || pcm.iter().any(|s| !s.is_finite()) {
            return Err("Invalid MiniCPM-o PCM".into());
        }
        for sample in &mut pcm {
            *sample = sample.clamp(-0.99, 0.99)
        }
        Ok(pcm)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::*;
    use super::*;
    #[test]
    #[ignore = "requires the official HiFT and Step-Audio2 oracle"]
    fn vocoder_oracle() {
        let _scope = compute();
        let model = model();
        let net = model.net(&model.hift);
        let mel = channels(&fixture("mel"));
        let f0 = net.pitch(&mel, mel.len() / MEL).unwrap();
        compare("pitch", &f0, 0.05);
        let source = net
            .excitation(&fixture("pitch"), &fixture("excitation_noise"))
            .unwrap();
        compare("excitation", &source, 0.05);
        let excitation = fixture("excitation");
        let start = std::time::Instant::now();
        let pcm = net
            .wave(&mut Vocoder::new(17), &mel, &excitation, &|| false)
            .unwrap();
        eprintln!("hift seconds {}", start.elapsed().as_secs_f64());
        compare("waveform", &pcm, 0.1);
        let mut stream = Vocoder::new(17);
        let mut speech = vec![];
        for suffix in ["", "1", "2", "3"] {
            let mel = fixture(&format!("mel{suffix}"));
            let noise = fixture(&format!("excitation_noise{suffix}"));
            speech.extend(
                stream
                    .chunk(&model, &mel, suffix == "3", &noise, &|| false)
                    .unwrap(),
            );
        }
        assert_eq!(speech.len(), 83520);
        assert!(speech[..TAIL].iter().all(|&v| v == 0.));
        compare("stream_pcm", &speech, 0.1);
    }
}
