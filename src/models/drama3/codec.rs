//! 44.1 kHz Fish DAC. The 10-codebook RVQ, 4-layer causal encoder,
//! two resamplers and Snake decoder match the existing DAC graph. Fish's
//! post-RVQ transformer is MHA (16 KV heads, 3072 FFN), unlike ArkTTS.
use super::MAX_FRAMES;
use crate::compute::ComputePolicy;
use crate::core::loader::GGUFLoader;
use crate::core::tensor::{require_tensor_type, GGMLType, MetaValue, TensorSource};
use crate::format::safetensors::SafetensorSource;
use crate::models::arktts::codec::Codec as Dac;
use std::path::Path;

// ModelScope fishaudio/drama-3 codec.pth, revision 0d8b1b5c.
const SOURCE_SHA: &str = "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f";
const TENSORS: usize = 455;

#[derive(yoke::Yokeable)]
struct BoundDac<'a>(Dac<'a>);

pub(super) struct Codec {
    weights: yoke::Yoke<BoundDac<'static>, Box<dyn TensorSource>>,
    pool: rayon::ThreadPool,
}

fn check_identity(sha: Option<&str>, tensors: usize) -> Result<(), String> {
    if sha != Some(SOURCE_SHA) || tensors != TENSORS {
        return Err("Drama 3: incompatible codec identity or tensor inventory".into());
    }
    Ok(())
}

fn open(dir: &Path) -> Result<Box<dyn TensorSource>, String> {
    let safe = dir.join("codec.safetensors");
    let gguf = dir.join("codec.gguf");
    match (safe.is_file(), gguf.is_file()) {
        (true, true) => Err("Drama 3: ambiguous codec.safetensors and codec.gguf".into()),
        (false, false) => Err(format!(
            "Drama 3: missing codec.safetensors or codec.gguf in {}. Convert codec.pth with tools/oracle/drama3/convert_codec.py",
            dir.display()
        )),
        (false, true) => {
            let source = GGUFLoader::from_file(gguf)?;
            let meta = |key| source.metadata(key).and_then(MetaValue::to_string_val);
            if meta("general.architecture") != Some("drama3_codec") {
                return Err("Drama 3: expected drama3_codec GGUF component".into());
            }
            check_identity(meta("drama3_codec.source_sha256"), source.tensors().len())?;
            Ok(Box::new(source))
        }
        (true, false) => {
            let source = SafetensorSource::open(&[safe])?;
            // SafetensorSource intentionally exposes tensors only. Keep the
            // upstream file ID as four I64 words alongside the 455 weights.
            let key = "drama3_codec.source_sha256";
            require_tensor_type(&source, key, &[4], &[GGMLType::I64])?;
            let digest: String = source.tensor_slice(key).unwrap()
                .iter().map(|b| format!("{b:02x}")).collect();
            check_identity(Some(&digest), source.len() - 1)?;
            Ok(Box::new(source))
        }
    }
}

fn validate_frames(codes: &[[u32; 10]]) -> Result<(), String> {
    if codes.is_empty() || codes.len() > MAX_FRAMES {
        return Err(format!("Drama 3 DAC requires 1..={MAX_FRAMES} frames"));
    }
    for (index, frame) in codes.iter().enumerate() {
        if frame[0] >= 4096 || frame[1..].iter().any(|&code| code >= 1024) {
            return Err(format!(
                "Drama 3 DAC: invalid semantic or residual index at frame {index}"
            ));
        }
    }
    Ok(())
}

impl Codec {
    #[cfg(test)]
    pub(super) fn load(dir: &Path) -> Result<Self, String> {
        Self::load_with_compute(dir, 1, ComputePolicy::Cpu)
    }

    pub(super) fn load_with_compute(
        dir: &Path,
        threads: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if threads == 0 {
            return Err("Drama 3 codec requires a positive thread count".into());
        }
        crate::models::arktts::validate_compute(policy)?;
        let source = open(dir)?;
        let weights = yoke::Yoke::<BoundDac<'static>, _>::try_attach_to_cart(source, |s| {
            Dac::from_dac_weights(s, threads, policy, SOURCE_SHA.into(), 16, 3072)
                .map(BoundDac)
                .map_err(|e| format!("Drama 3 DAC: {e}"))
        })?;
        // The shared convolution operators use rayon. Keep their workers
        // inside this request's thread budget, independent of the global pool.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|err| format!("Drama 3 codec thread pool: {err}"))?;
        Ok(Self { weights, pool })
    }

    pub(super) fn encode(&self, input: &[f32]) -> Result<Vec<[u32; 10]>, String> {
        self.pool.install(|| self.weights.get().0.encode(input))
    }

    pub(super) fn decode(&self, codes: &[[u32; 10]]) -> Result<Vec<f32>, String> {
        validate_frames(codes)?;
        let trace = std::env::var_os("RMI_COMPUTE_TRACE").map(|_| std::time::Instant::now());
        let samples = self.pool.install(|| self.weights.get().0.decode(codes))?;
        if let Some(start) = trace {
            eprintln!(
                "drama3 stage=codec_decode frames={} elapsed_s={:.6}",
                codes.len(),
                start.elapsed().as_secs_f64()
            );
        }
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_frame_and_codebook_contract() {
        assert!(validate_frames(&[]).is_err());
        let mut frame = [1023; 10];
        frame[0] = 4095;
        validate_frames(&[frame]).unwrap();
        frame[0] = 4096;
        assert!(validate_frames(&[frame]).is_err());
        frame[0] = 0;
        frame[9] = 1024;
        assert!(validate_frames(&[frame]).is_err());
        assert!(validate_frames(&vec![[0; 10]; MAX_FRAMES + 1]).is_err());
    }

    #[test]
    fn shared_codec_requires_matching_source_and_inventory() {
        fn shareable<T: Send + Sync>() {}
        shareable::<Codec>();
        check_identity(Some(SOURCE_SHA), 455).unwrap();
        assert!(check_identity(Some(SOURCE_SHA), 454).is_err());
        assert!(check_identity(Some(SOURCE_SHA), 456).is_err());
        assert!(check_identity(None, 455).is_err());
        let other = "0".repeat(64);
        assert!(check_identity(Some(&other), 455).is_err());
    }

    // Generated by convert_codec.py --oracle. Tolerances follow the existing
    // F32 DAC envelope in tools/oracle/arktts/compare.py.
    #[test]
    #[ignore = "requires Drama 3 codec and RMI_DRAMA3_CODEC_ORACLE"]
    fn fish_dac_parity() {
        check_dac(ComputePolicy::Cpu);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[ignore = "requires a Vulkan device, Drama 3 codec and RMI_DRAMA3_CODEC_ORACLE"]
    fn fish_dac_vulkan_parity() {
        check_dac(ComputePolicy::Vulkan);
    }

    fn check_dac(compute: ComputePolicy) {
        #[derive(serde::Deserialize)]
        struct Fixture {
            input: Option<Vec<f32>>,
            codes: Vec<[u32; 10]>,
            waveform: Vec<f32>,
        }
        let dir = std::env::var("RMI_DRAMA3_DIR").unwrap();
        let path = std::env::var("RMI_DRAMA3_CODEC_ORACLE").unwrap();
        let fixture: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let codec = if compute == ComputePolicy::Cpu {
            Codec::load(Path::new(&dir))
        } else {
            Codec::load_with_compute(Path::new(&dir), 1, compute)
        }
        .unwrap();
        if let Some(input) = fixture.input {
            assert_eq!(codec.encode(&input).unwrap(), fixture.codes);
        }
        let codes = fixture.codes;
        let samples = codec.decode(&codes).unwrap();
        assert_eq!(samples.len(), codes.len() * 2048);
        assert_eq!(samples.len(), fixture.waveform.len());
        let (max_abs, squared) = samples
            .iter()
            .zip(&fixture.waveform)
            .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
            .fold((0.0_f64, 0.0_f64), |(m, sum), e| (m.max(e), sum + e * e));
        let rmse = (squared / samples.len() as f64).sqrt();
        eprintln!(
            "Fish DAC codes={codes:?} PCM={} max_abs={max_abs:e} rmse={rmse:e}",
            samples.len()
        );
        assert!(max_abs < 2e-4 && rmse < 2e-5);
    }
}
