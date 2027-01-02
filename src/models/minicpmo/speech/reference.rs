//! Voice conditioning from a 16 kHz reference. The speaker vector, S3 codes
//! and aligned 24 kHz mel all participate in building the flow prefix.
use super::super::audio::{S3_BINS as BINS, S3_DIM as D};
use super::*;
use crate::models::dots::speaker::{kaldi_fbank, CamPlus};
use crate::ops::audio::frontend::RealFft;
use crate::ops::{dot_f32, gelu_erf_inplace, rope_neox_inplace, vec_add_into};

pub(super) fn validate(s: &dyn TensorSource) -> Result<()> {
    check_arch(s, "minicpmo_reference")?;
    check_shape(
        s,
        "s3.quantizer.project_in.weight",
        &[1280, 8],
        GGMLType::F32,
    )?;
    check_shape(s, "prompt.resample", &[16, 3], GGMLType::F32)?;
    CamPlus::with_output_dim(s, 192).map(|_| ())
}

pub(crate) fn validate_pcm(pcm: &[f32]) -> Result<()> {
    if !(8000..=160000).contains(&pcm.len())
        || pcm.iter().any(|v| !v.is_finite() || v.abs() > 1.)
        || pcm.iter().all(|v| v.abs() < 1e-4)
    {
        return Err("Expected 0.5–10 s of non-silent 16 kHz reference speech".into());
    }
    Ok(())
}

impl Speech {
    pub(super) fn clone_prompt(
        &self,
        pcm: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<flow::Cache> {
        validate_pcm(pcm)?;
        check_cancel(cancel)?;
        let net = self.net(
            self.reference
                .as_ref()
                .ok_or("Voice cloning needs token2wav-gguf/reference.gguf")?,
        );
        let (speaker, codes, mel) = net.reference_features(pcm, cancel)?;
        let mut cache = flow::Cache::empty(speaker, self.version()?);
        self.flow_chunk(
            &mut cache,
            &codes,
            false,
            Some(&mel),
            &Noise::new(0).normal(mel.len()),
            cancel,
        )?;
        cache.freeze_prompt();
        Ok(cache)
    }
}

fn pack(digits: &[f32]) -> u32 {
    digits
        .iter()
        .rev()
        // The exported quantizer shrinks each digit before rounding and shifting it.
        .fold(0, |n, x| {
            n * 3 + ((0.999 * x.tanh()).round_ties_even() + 1.) as u32
        })
}

impl Encoder<'_> {
    pub(super) fn reference_features(
        &self,
        pcm: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>)> {
        let speaker = CamPlus::with_output_dim(self.source, 192)?
            .encode_with_pooling(&kaldi_fbank(pcm), true)?;
        let digits = self.s3_digits(&self.s3_mel(pcm)?, cancel)?;
        let mut codes: Vec<_> = digits.chunks_exact(8).map(pack).collect();
        let mel = self.prompt_mel(pcm, 2 * codes.len())?;
        // Step-Audio2 1.0.6 pads the prompt with three silence codes.
        codes.extend([4218; LOOKAHEAD]);
        Ok((speaker, codes, mel))
    }

    fn s3_mel(&self, pcm: &[f32]) -> Result<Vec<f32>> {
        let filters = self.param("s3.filters", &[201, 128])?;
        super::super::audio::whisper_features(pcm, &filters, pcm.len() / 160)
    }

    // A single compressed block needs the ordinary projection bindings.
    #[cfg(feature = "vulkan")]
    fn float_s3(&self) -> bool {
        let projections = [
            "attn.query",
            "attn.key",
            "attn.value",
            "attn.out",
            "mlp.0",
            "mlp.2",
        ];
        (0..6).all(|i| {
            projections.iter().all(|name| {
                self.source
                    .tensor_info(&format!("s3.blocks.{i}.{name}.weight"))
                    .is_some_and(|w| matches!(w.ggml_type, GGMLType::F16 | GGMLType::F32))
            })
        })
    }

    fn s3_digits(&self, mel: &[f32], cancel: &dyn Fn() -> bool) -> Result<Vec<f32>> {
        #[cfg(feature = "vulkan")]
        if crate::compute::ComputePolicy::legacy() != crate::compute::ComputePolicy::Cpu
            && self.float_s3()
        {
            if let Some(digits) = super::super::device::tower(|ctx| {
                super::super::audio::s3(ctx, self.source, mel, cancel)
            })? {
                return Ok(digits);
            }
        }
        let y = self.convolution("s3.conv1", mel, BINS, 2, D, GGMLType::F32)?;
        let mut x = self.convolution("s3.conv2", &y, D, 2, D, GGMLType::F32)?;
        let rows = x.len() / D;
        for layer in 0..6 {
            check_cancel(cancel)?;
            let name = format!("s3.blocks.{layer}");
            let att = format!("{name}.attn");
            let a = self.norm(&format!("{name}.attn_ln"), &x, D, 1e-5)?;
            let rotate = |suffix: &str, bias: bool| -> Result<Vec<f32>> {
                let mut v = self.project(&format!("{att}.{suffix}"), &a, D, D, bias)?;
                for (i, row) in v.chunks_exact_mut(D).enumerate() {
                    rope_neox_inplace(row, i, 64, 10000.);
                }
                Ok(v)
            };
            let v = self.linear(&format!("{att}.value"), &a, D, D)?;
            let context = super::super::vision::attend(
                self.pool,
                &rotate("query", true)?,
                &rotate("key", false)?,
                &v,
                D,
                20,
            )?;
            let mut y = self.linear(&format!("{att}.out"), &context, D, D)?;
            // Depthwise finite-memory branch is parallel to the output projection.
            let kernel = self.param(&format!("{att}.fsmn_block.weight"), &[31, 1, D as u64])?;
            let mut column = vec![0.; rows + 30];
            for (channel, taps) in kernel.chunks_exact(31).enumerate() {
                for (i, row) in v.chunks_exact(D).enumerate() {
                    column[i + 15] = row[channel]
                }
                for (i, row) in y.chunks_exact_mut(D).enumerate() {
                    row[channel] += column[i + 15] + dot_f32(taps, &column[i..i + 31], 31);
                }
            }
            vec_add_into(&y, &mut x);
            let b = self.norm(&format!("{name}.mlp_ln"), &x, D, 1e-5)?;
            let mut h = self.linear(&format!("{name}.mlp.0"), &b, D, 4 * D)?;
            gelu_erf_inplace(&mut h);
            vec_add_into(
                &self.linear(&format!("{name}.mlp.2"), &h, 4 * D, D)?,
                &mut x,
            );
        }
        let digits = self.linear("s3.quantizer.project_in", &x, D, 8)?;
        if digits.iter().any(|x| !x.is_finite()) {
            return Err("Invalid S3 quantizer output".into());
        }
        Ok(digits)
    }

    fn prompt_mel(&self, pcm: &[f32], frames: usize) -> Result<Vec<f32>> {
        // torchaudio 2:3 polyphase sinc, width 7, zero padded at both ends.
        let kernel = self.param("prompt.resample", &[16, 3])?;
        let mut input = vec![0.; pcm.len() + 16];
        input[7..7 + pcm.len()].copy_from_slice(pcm);
        let wave: Vec<_> = (0..(3 * pcm.len()).div_ceil(2))
            .map(|i| {
                let offset = i / 3 * 2;
                let phase = i % 3 * 16;
                dot_f32(&input[offset..offset + 16], &kernel[phase..phase + 16], 16)
            })
            .collect();
        const N: usize = 1920;
        const HOP: usize = 480;
        const PAD: usize = (N - HOP) / 2;
        let filters = self.param("prompt.filters", &[961, MEL as u64])?;
        let mut fft = RealFft::new(N).map_err(|e| format!("{e:?}"))?;
        let hann: Vec<_> = (0..N)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos())
            .collect();
        let mut window = vec![0.; N];
        let mut spectrum = vec![0.; N / 2 + 1];
        let mut mel = Vec::with_capacity(frames * MEL);
        for t in 0..frames {
            let start = t.min(wave.len() / HOP - 1) * HOP;
            for (i, value) in window.iter_mut().enumerate() {
                let j = (start + i).abs_diff(PAD);
                let j = if j >= wave.len() {
                    2 * wave.len() - 2 - j
                } else {
                    j
                };
                *value = wave[j] * hann[i];
            }
            fft.power(&window, &mut spectrum);
            for value in &mut spectrum {
                *value = (*value + 1e-9).sqrt()
            }
            for filter in filters.chunks_exact(spectrum.len()) {
                mel.push(dot_f32(&spectrum, filter, spectrum.len()).max(1e-5).ln())
            }
        }
        Ok(mel)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::*;
    use super::*;
    #[test]
    fn reference_guards_and_s3_radix() {
        assert!(validate_pcm(&[0.; 16000]).is_err());
        assert!(validate_pcm(&[0.1; 7999]).is_err());
        assert!(validate_pcm(&[f32::NAN; 8000]).is_err());
        assert_eq!(pack(&[10.; 8]), 6560);
        assert_eq!(pack(&[10., 0., -10.]), 5);
        let edge = 0.50025_f32.atanh();
        assert_eq!(pack(&[edge, -edge]), 4);
        assert_eq!(pack(&[0.501_f32.atanh(), -0.501_f32.atanh()]), 2);
    }
    #[test]
    #[ignore = "requires the converted reference weights, WAV and ONNX oracle"]
    fn voice_reference_oracle() {
        let _scope = compute();
        let model = model();
        let net = model.net(model.reference.as_ref().unwrap());
        let wave = std::fs::read(std::env::var_os("MINICPMO_WAV").unwrap()).unwrap();
        let pcm = crate::ops::audio::frontend::decode_pcm16_wav(&wave).unwrap();
        let speaker = CamPlus::with_output_dim(net.source, 192)
            .unwrap()
            .encode_with_pooling(&kaldi_fbank(&pcm), true)
            .unwrap();
        let expected = fixture("speaker");
        let cosine = dot_f32(&speaker, &expected, 192)
            / (dot_f32(&speaker, &speaker, 192) * dot_f32(&expected, &expected, 192)).sqrt();
        eprintln!("speaker cosine={cosine}");
        assert!(cosine > 0.99);

        let mel = net.s3_mel(&pcm).unwrap();
        compare("s3_mel", &mel, 0.05);
        let digits = net.s3_digits(&mel, &|| false).unwrap();
        compare("s3_digits", &digits, 0.05);
        let codes: Vec<_> = digits.chunks_exact(8).map(pack).collect();
        let ids = fixture("s3_codes");
        assert_eq!(ids.len(), codes.len());
        let n = codes
            .iter()
            .zip(&ids)
            .filter(|(a, b)| **a == **b as u32)
            .count();
        eprintln!("reference code agreement {n}/{}", ids.len());
        assert!(n * 100 > ids.len() * 95);
        compare(
            "prompt_mel",
            &net.prompt_mel(&pcm, 2 * codes.len()).unwrap(),
            0.05,
        );
        compare("speaker", &speaker, 0.05);
    }
}
