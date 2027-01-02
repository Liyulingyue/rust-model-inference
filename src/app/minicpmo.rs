//! Loading and input handling shared by the CLI and HTTP voice routes.
use crate::app::{text::RuntimeOptions, CliOptions};
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::models::minicpmo::{
    conversation::{LanguageModel, VoiceEngine},
    speech::{version_of, Speech},
    Version,
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use std::{io::Read, sync::Arc};

const MAX_REFERENCE_BYTES: usize = 2 * 1024 * 1024;
// Allow the Base64 expansion and JSON envelope of a 2 MiB reference WAV.
pub(super) const VOICE_MESSAGE_LIMIT: usize = 3 * 1024 * 1024;

fn token2wav_files(
    root: &std::path::Path,
    duplex: bool,
    version: Version,
) -> Result<Option<Vec<u32>>, String> {
    let vocoder = match version {
        Version::V45 => "hifigan2.gguf",
        Version::V55 => "causal_hift.gguf",
    };
    let missing: Vec<_> = [
        "encoder.gguf",
        "flow_extra.gguf",
        "flow_matching.gguf",
        vocoder,
        "prompt_cache.gguf",
    ]
    .into_iter()
    .filter(|name| !root.join(name).is_file())
    .collect();
    if !missing.is_empty() {
        return Err(format!(
            "MiniCPM-o --tts-mmproj {} is missing {}",
            root.display(),
            missing.join(", ")
        ));
    }
    if version == Version::V55 {
        return Ok(None);
    }
    let mask = root.join("tokenizer_config.json");
    if mask.try_exists().map_err(|e| e.to_string())? {
        #[derive(serde::Deserialize)]
        struct Tokenizer {
            bad_token_ids: Vec<u32>,
        }
        let mut ids = serde_json::from_reader::<_, Tokenizer>(std::io::BufReader::new(
            std::fs::File::open(mask).map_err(|e| e.to_string())?,
        ))
        .map_err(|e| format!("Invalid MiniCPM-o tokenizer_config.json: {e}"))?
        .bad_token_ids;
        ids.sort_unstable();
        ids.dedup();
        if ids.len() != 6965 || ids.last().is_some_and(|&id| id >= 151643) {
            return Err(format!(
                "MiniCPM-o 4.5 tokenizer_config.json expects 6965 distinct bad_token_ids below 151643, got {} distinct IDs (largest {}). Use the tokenizer from the same release.",
                ids.len(), ids.last().map_or_else(|| "none".into(), u32::to_string)
            ));
        }
        Ok(Some(ids))
    } else if duplex {
        Err("Duplex requires the original tokenizer_config.json in --tts-mmproj".into())
    } else {
        Ok(None)
    }
}

pub(super) fn load(opts: RuntimeOptions, options: &CliOptions) -> Result<Arc<VoiceEngine>, String> {
    if options.top_k.is_some()
        || options.top_p.is_some()
        || options.repetition_penalty.is_some()
        || options.steps.is_some()
        || options.cfg_scale.is_some()
        || options.instruction.is_some()
        || options.thinking == Some(true)
    {
        return Err("MiniCPM-o speech uses its own sampling policy. Only --temp, --seed and the token budget are configurable".into());
    }
    if options
        .temperature
        .is_some_and(|t| !(0.0..=2.).contains(&t))
    {
        return Err("--temp must be in [0,2]".into());
    }
    if options.language.is_some()
        || options.voice.is_some()
        || options.speed.is_some()
        || options.ref_text.is_some()
        || options.pronunciations.is_some()
        || options.edit
        || options.realtime_vad.is_some()
        || options.jev
        || options.bench
        || options.profile
        || options.embedding
        || options.dump_logits
        || options.serve && options.ref_audio.is_some()
    {
        return Err("MiniCPM-o uses a reference recording or its default voice. Set reference_audio per server request".into());
    }
    let path = options.tts_model.as_deref().ok_or("Missing --tts-model")?;
    let root = options
        .tts_mmproj
        .as_deref()
        .ok_or("--tts-mmproj must be the token2wav-gguf directory")?;
    let tts: Arc<dyn crate::core::tensor::TensorSource> =
        open_model_source(path, ComponentRole::Llm)
            .map_err(|e| e.to_string())?
            .into();
    let version = version_of(&*tts)?;
    let forbidden = token2wav_files(root, options.duplex, version)?;
    let open = |name: &str| {
        open_model_source(&root.join(name), ComponentRole::Mmproj)
            .map(Arc::from)
            .map_err(|e| format!("{name}: {e}"))
    };
    let speech = Speech {
        tts,
        encoder: open("encoder.gguf")?,
        extra: open("flow_extra.gguf")?,
        flow: open("flow_matching.gguf")?,
        hift: open(match version {
            Version::V45 => "hifigan2.gguf",
            Version::V55 => "causal_hift.gguf",
        })?,
        prompt: open("prompt_cache.gguf")?,
        reference: if version == Version::V45 {
            root.join("reference.gguf")
                .try_exists()
                .map_err(|e| e.to_string())?
                .then(|| open("reference.gguf"))
                .transpose()?
        } else {
            None
        },
        // Duplex microphone and speech decoding run concurrently.
        pool: Arc::new(crate::ComputePool::new(opts.pool.n_threads())),
    };
    if options.ref_audio.is_some() && opts.audio_mmproj.is_none() {
        return Err("Reference audio requires --audio-mmproj".into());
    }
    if options.ref_audio.is_some()
        && speech.reference.is_none()
        && !(version == Version::V55 && options.duplex)
    {
        return Err(
            "Voice cloning requires --audio-mmproj and token2wav-gguf/reference.gguf".into(),
        );
    }
    let llm = LanguageModel::from_source(
        version,
        opts.source.clone(),
        opts.tokenizer.clone(),
        opts.pool.clone(),
    )?;
    let engine = VoiceEngine {
        capacity: opts.capacity_for(llm.context_length()),
        llm,
        speech,
        forbidden,
        audio: opts.audio_mmproj,
        vision: opts.mmproj,
        kv: opts.kv_format,
        compute: opts.compute,
    };
    engine.validate()?;
    Ok(Arc::new(engine))
}

pub(super) fn reference_base64(data: &str) -> Result<Vec<f32>, String> {
    if data.len() > MAX_REFERENCE_BYTES.div_ceil(3) * 4 {
        return Err("Reference recording exceeds 2 MiB".into());
    }
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| "Expected base64 reference audio")?;
    decode_reference(&bytes)
}

fn decode_reference(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.is_empty() || bytes.len() > MAX_REFERENCE_BYTES {
        return Err("Expected a nonempty reference recording up to 2 MiB".into());
    }
    // Reference uploads are data only. Decode WAV locally without a media subprocess.
    let wav =
        crate::ops::audio::frontend::decode_pcm16_wav_any_bounded(bytes, MAX_REFERENCE_BYTES / 2)
            .map_err(|e| format!("Expected a PCM16 reference WAV: {e:?}"))?;
    // Bound the number of rational resampling phases for untrusted headers.
    let rate = wav.sample_rate;
    if !(8000..=96000).contains(&rate) || rate % 25 != 0 || wav.channels > 2 {
        return Err("Use mono or stereo reference audio at a standard 8–96 kHz sample rate".into());
    }
    let mut pcm = if wav.channels == 1 {
        wav.samples
    } else {
        wav.samples
            .chunks_exact(2)
            .map(|pair| (pair[0] + pair[1]) * 0.5)
            .collect()
    };
    if rate != 16000 {
        if pcm.len() > rate as usize * 10 {
            return Err("Reference audio exceeds 10 seconds".into());
        }
        pcm = crate::models::dots::speaker::Resampler::new(rate, 16000).resample(&pcm);
        for sample in &mut pcm {
            *sample = sample.clamp(-1., 1.);
        }
    }
    crate::models::minicpmo::speech::validate_reference(&pcm)?;
    Ok(pcm)
}

pub(super) fn read_reference(options: &CliOptions) -> Result<Option<Vec<f32>>, String> {
    options
        .ref_audio
        .as_deref()
        .map(|path| {
            let mut bytes = Vec::new();
            std::fs::File::open(path)
                .and_then(|file| {
                    file.take(MAX_REFERENCE_BYTES as u64 + 1)
                        .read_to_end(&mut bytes)
                })
                .map_err(|e| format!("reference audio: {e}"))?;
            decode_reference(&bytes)
        })
        .transpose()
}

pub(super) fn seed(options: &CliOptions) -> Result<u64, String> {
    options
        .seed
        .unwrap_or(42)
        .try_into()
        .map_err(|_| "MiniCPM-o requires a nonnegative seed".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::wav::encode_wav_pcm16_channels;

    #[test]
    fn token2wav_reports_incomplete_components_and_tokenizer_version() {
        let dir = std::env::temp_dir().join(format!("minicpmo-{}", rand::random::<u64>()));
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("flow_matching.gguf"), []).unwrap();
        let err = token2wav_files(&dir, false, Version::V45).unwrap_err();
        for name in [
            "encoder.gguf",
            "flow_extra.gguf",
            "hifigan2.gguf",
            "prompt_cache.gguf",
        ] {
            assert!(err.contains(name));
            std::fs::write(dir.join(name), []).unwrap();
        }
        assert_eq!(token2wav_files(&dir, false, Version::V45).unwrap(), None);
        assert!(token2wav_files(&dir, true, Version::V45)
            .unwrap_err()
            .contains("tokenizer_config.json"));
        std::fs::write(
            dir.join("tokenizer_config.json"),
            br#"{"bad_token_ids":[2,2,151643]}"#,
        )
        .unwrap();
        let err = token2wav_files(&dir, true, Version::V45).unwrap_err();
        assert!(err.contains("6965") && err.contains("2 distinct IDs (largest 151643)"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn v55_requires_causal_hift_without_a_tokenizer_mask() {
        let dir = std::env::temp_dir().join(format!("minicpmo-v55-{}", rand::random::<u64>()));
        std::fs::create_dir(&dir).unwrap();
        for name in [
            "encoder.gguf",
            "flow_extra.gguf",
            "flow_matching.gguf",
            "prompt_cache.gguf",
            "causal_hift.gguf",
        ] {
            std::fs::write(dir.join(name), []).unwrap();
        }
        assert_eq!(token2wav_files(&dir, true, Version::V55).unwrap(), None);
        std::fs::remove_file(dir.join("causal_hift.gguf")).unwrap();
        let err = token2wav_files(&dir, true, Version::V55).unwrap_err();
        assert!(err.contains("causal_hift.gguf"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reference_wav_is_bounded_and_resampled_locally() {
        let stereo = [0., 0.5].repeat(12000);
        let wav = encode_wav_pcm16_channels(&stereo, 24000, 2).unwrap();
        let mono = reference_base64(&STANDARD.encode(&wav)).unwrap();
        assert!(reference_base64("file:///example.wav").is_err());
        assert!(reference_base64(&"A".repeat(VOICE_MESSAGE_LIMIT)).is_err());
        assert_eq!(mono.len(), 8000);
        assert!((mono[4000] - 0.25).abs() < 0.001);
        for (rate, len) in [(16000, 7999), (16000, 160001), (32001, 32001)] {
            let invalid = encode_wav_pcm16_channels(&vec![0.2; len], rate, 1).unwrap();
            assert!(decode_reference(&invalid).is_err());
        }
        assert!(decode_reference(b"file:///example.wav").is_err());
        assert!(decode_reference(&vec![0; MAX_REFERENCE_BYTES + 1]).is_err());
        let silent = encode_wav_pcm16_channels(&[0.; 8000], 16000, 1).unwrap();
        assert!(decode_reference(&silent).is_err());
    }
}
