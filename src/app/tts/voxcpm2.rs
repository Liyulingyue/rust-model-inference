use crate::app::cli::{init_rayon_global_pool, resolve_thread_count, CliOptions};
use crate::core::tensor::TensorSource;
use crate::format::wav::encode_wav_pcm16_channels;
use crate::models::voxcpm2::{self, Sampling, SpeechRequest};
use std::{io::Read, path::Path, sync::Arc, time::Instant};

pub(crate) fn validate_voxcpm2_options(options: &CliOptions) -> Result<Sampling, String> {
    if !options.tts {
        return Err("VoxCPM2 requires --tts".into());
    }
    if let Some(flag) = &options.invalid_budget_flag {
        return Err(format!("VoxCPM2 {flag} requires a positive integer"));
    }
    if options.supplied_flags.iter().any(|f| f == "--threads")
        && !(1..=256).contains(&options.threads)
    {
        return Err("VoxCPM2 --threads must be in 1..=256".into());
    }
    for flag in &options.supplied_flags {
        let common = matches!(
            flag.as_str(),
            "--model"
                | "--tts"
                | "--threads"
                | "--compute"
                | "--gpu"
                | "--steps"
                | "--seed"
                | "--cfg-scale"
                | "--max-tokens"
        );
        let cli = !options.serve
            && matches!(
                flag.as_str(),
                "--prompt"
                    | "--input"
                    | "--out"
                    | "--overwrite"
                    | "--ref-audio"
                    | "--ref-text"
                    | "--reference"
            );
        // The style instruction is the one content flag a server may carry:
        // it becomes the default for every request, and a request may
        // override it. The audio flags stay per request (the HTTP fields
        // cover them).
        let shared = flag.as_str() == "--instruction";
        if !(common || cli || shared || options.serve && flag == "--serve") {
            return Err(format!("VoxCPM2 --tts does not support {flag}"));
        }
    }
    if !options.serve {
        if options.prompt.is_some() == options.input.is_some() {
            return Err("VoxCPM2 --tts requires exactly one of --prompt and --input".into());
        }
        if options
            .prompt
            .as_ref()
            .is_some_and(|value| value.trim().is_empty())
        {
            return Err("VoxCPM2 --prompt must be nonempty".into());
        }
        if options
            .out
            .as_ref()
            .is_none_or(|path| path.as_os_str().is_empty())
        {
            return Err("VoxCPM2 --tts requires --out".into());
        }
        if let Some(text) = &options.ref_text {
            if options.ref_audio.is_none() || text.trim().is_empty() {
                return Err(
                    "VoxCPM2 --ref-text requires --ref-audio and a nonempty transcript".into(),
                );
            }
            if options.instruction.is_some() {
                return Err("VoxCPM2 --instruction cannot be combined with --ref-text".into());
            }
        }
        if options.references.len() > 1
            || (!options.references.is_empty()
                && options.ref_audio.is_some()
                && options.ref_text.is_none())
        {
            return Err(
                "VoxCPM2 accepts one isolated reference WAV. Use --ref-text for continuation audio"
                    .into(),
            );
        }
    }
    let defaults = Sampling::default();
    let sampling = Sampling {
        steps: options.steps.unwrap_or(defaults.steps),
        max_patches: options.max_tokens.unwrap_or(defaults.max_patches),
        cfg: options.cfg_scale.unwrap_or(defaults.cfg),
        seed: options
            .seed
            .map(u32::try_from)
            .transpose()
            .map_err(|_| "VoxCPM2 --seed must be in 0..=4294967295".to_string())?,
    };
    options.validate_compute_mode()?;
    sampling.validate()?;
    Ok(sampling)
}

/// Claim a VoxCPM2 source before generic CLI dispatch, including invalid task
/// combinations. Leave all other sources available to the caller.
pub fn try_run_voxcpm2_cli(
    options: &CliOptions,
    source: &mut Option<Box<dyn TensorSource>>,
) -> Option<Result<(), String>> {
    if source.as_deref().is_some_and(voxcpm2::matches_source) {
        return source
            .take()
            .map(|source| run_voxcpm2_cli(options, Arc::from(source)));
    }
    None
}

/// Self-contained speech CLI. Both text sources and the WAV files are
/// read before constructing the inference engine.
fn run_voxcpm2_cli(options: &CliOptions, source: Arc<dyn TensorSource>) -> Result<(), String> {
    let sampling = validate_voxcpm2_options(options)?;
    let started = Instant::now();
    let output = options.out.as_ref().ok_or("VoxCPM2 requires --out")?;
    if !options.overwrite && output.exists() {
        return Err(format!(
            "Output {} already exists (use --overwrite)",
            output.display()
        ));
    }
    let text = if let Some(prompt) = &options.prompt {
        prompt.clone()
    } else {
        let path = options
            .input
            .as_ref()
            .ok_or("VoxCPM2 requires --prompt or --input")?;
        let input: Box<dyn Read> = if path == Path::new("-") {
            Box::new(std::io::stdin().lock())
        } else {
            Box::new(
                std::fs::File::open(path).map_err(|e| format!("Open {}: {e}", path.display()))?,
            )
        };
        let mut bytes = Vec::new();
        input
            .take(voxcpm2::MAX_TEXT_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| format!("Read VoxCPM2 text: {e}"))?;
        if bytes.len() > voxcpm2::MAX_TEXT_BYTES {
            return Err(format!(
                "VoxCPM2 input must be at most {} UTF-8 bytes",
                voxcpm2::MAX_TEXT_BYTES
            ));
        }
        String::from_utf8(bytes).map_err(|e| format!("Read VoxCPM2 text: {e}"))?
    };
    let read_audio = |path: Option<&Path>| -> Result<Vec<f32>, String> {
        let Some(path) = path else {
            return Ok(Vec::new());
        };
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|file| {
                file.take(voxcpm2::MAX_WAV_BYTES as u64 + 1)
                    .read_to_end(&mut bytes)
            })
            .map_err(|e| format!("Read {}: {e}", path.display()))?;
        voxcpm2::audio_from_wav(&bytes)
    };
    let continuation = options
        .ref_audio
        .as_deref()
        .filter(|_| options.ref_text.is_some());
    let reference = options.references.first().map(|p| p.as_path()).or_else(|| {
        options
            .ref_audio
            .as_deref()
            .filter(|_| options.ref_text.is_none())
    });
    let request = SpeechRequest {
        text,
        instruction: options.instruction.clone(),
        reference: read_audio(reference)?,
        continuation: read_audio(continuation)?,
        transcript: options.ref_text.clone(),
        sampling,
    };
    request.validate_shape()?;
    let _scope = options.compute_policy().configure_cli()?;
    options.report_tts_device_path(voxcpm2::ARCHITECTURE);
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = resolve_thread_count(options.threads, available);
    init_rayon_global_pool(threads);
    let model = voxcpm2::Model::load(source, threads, options.compute_policy())?;
    let request = model.prepare(request)?;
    let (samples, stats) = model.synthesize(&request, || false)?;
    let wav = encode_wav_pcm16_channels(&samples, voxcpm2::SAMPLE_RATE, 1)?;
    crate::app::write_output_atomically(output, &wav, options.overwrite)?;
    eprintln!(
        "VoxCPM2 seed={} patches={} samples={} elapsed={:.3}s",
        stats.seed,
        stats.patches,
        samples.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_voxcpm2_options;

    fn options(args: &[&str]) -> crate::app::cli::CliOptions {
        let mut all = vec!["rmi", "--tts"];
        all.extend_from_slice(args);
        crate::app::cli::parse_cli_options(&all.into_iter().map(str::to_string).collect::<Vec<_>>())
            .unwrap()
    }

    #[test]
    fn the_server_may_carry_an_instruction_but_not_the_audio_flags() {
        let served = options(&["--serve", "--instruction", "轻声"]);
        validate_voxcpm2_options(&served).unwrap();
        assert_eq!(served.instruction.as_deref(), Some("轻声"));
        for flag in [
            vec!["--serve", "--reference", "ref.wav"],
            vec!["--serve", "--ref-audio", "ref.wav", "--ref-text", "你好"],
            vec!["--serve", "--prompt", "你好"],
        ] {
            let error = validate_voxcpm2_options(&options(&flag)).unwrap_err();
            assert!(error.contains("does not support"), "{error}");
        }
    }
}
