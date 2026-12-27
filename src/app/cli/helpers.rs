use std::time::Duration;

use super::types::CliOptions;
use crate::core::scratchpad::KvFormat;

pub fn validate_unimerge_options(
    options: &CliOptions,
    source: &dyn crate::core::tensor::TensorSource,
) -> Result<(), String> {
    // The generic ChatML fallback would silently disable thinking on 4B and 9B.
    if options.chat_template_file.is_none()
        && source
            .metadata("tokenizer.chat_template")
            .and_then(|v| v.to_string_val())
            .is_none_or(|s| s.trim().is_empty())
    {
        return Err("UniMerge needs tokenizer.chat_template or --chat-template-file".into());
    }
    validate_unimerge_modes(options)
}

fn validate_unimerge_modes(options: &CliOptions) -> Result<(), String> {
    if options.invalid_kv_cache
        || (options.kv_format_explicit && options.kv_format != KvFormat::F32)
    {
        return Err("UniMerge supports only --kv-cache f32".into());
    }
    // The hybrid generator does not consume these flags.
    for (enabled, flag) in [
        (options.embedding, "--embedding"),
        (options.rerank, "--rerank"),
        (options.tts, "--tts"),
        (options.audio.is_some(), "--audio"),
        (options.bench, "--bench"),
        (options.profile, "--profile"),
        (options.dump_logits, "--dump-logits"),
        (options.chat_template.is_some(), "--chat-template"),
    ] {
        if enabled {
            return Err(format!("{flag} is not supported for UniMerge"));
        }
    }
    if options
        .image
        .as_deref()
        .is_some_and(|p| p.as_os_str().is_empty())
    {
        return Err("Missing value for --image".into());
    }
    if (options.image.is_some() || options.video.is_some())
        && options
            .mmproj
            .as_deref()
            .is_none_or(|p| p.as_os_str().is_empty())
    {
        return Err("UniMerge image and video input require a matching --mmproj".into());
    }
    let speculative = options.effective_mtp_draft() > 0
        || options.dspark_model.is_some()
        || options.effective_ngram_draft() > 0;
    if speculative
        && (options.jev
            || options.image.is_some()
            || options.video.is_some()
            || options.tts_model.is_some())
    {
        return Err("UniMerge speculative decoding requires text generation without media".into());
    }
    if options.video.is_some() && (options.image.is_some() || options.tts_model.is_some()) {
        return Err("UniMerge video requires a single clip without images or TTS".into());
    }
    Ok(())
}

pub fn validate_qwen3vl_decoder_mode(
    arch: &str,
    dump_logits: bool,
    bench: bool,
    profile: bool,
    kv_format: KvFormat,
    interactive: bool,
) -> Result<(), String> {
    if arch != "qwen3vl" {
        return Ok(());
    }
    let unsupported = if dump_logits {
        Some("--dump-logits")
    } else if bench {
        Some("--bench")
    } else if profile {
        Some("--profile")
    } else if kv_format == KvFormat::F32 {
        Some("--kv-cache f32")
    } else if interactive {
        Some("interactive mode")
    } else {
        None
    };
    match unsupported {
        Some(option) => Err(format!(
            "{option} is not supported for qwen3vl; use default F16 generation"
        )),
        None => Ok(()),
    }
}

/// The thread count used when `--threads` is not given.
///
/// This is a **guard against oversubscription**, not a tuning constant: on a
/// heavily threaded host the decode step gets *slower* past a point. The
/// number comes from the 18-core aarch64 box in `docs/develop/TODO.md`
/// (TODO-052), where 8 threads beat 16 (2 833 ms vs 3 669 ms for 64 tokens)
/// and 20 (4 212 ms).
///
/// It is not the optimum everywhere, and the curve is not a function of the
/// core count alone:
///
/// * On a hybrid Core Ultra 5 125H (4 P + 8 E + 2 LP cores) a small model
///   decodes ~21% faster on 12 threads than on 8, while 18 threads (every
///   logical core) is 30% slower than 12.
/// * On the same machine a large model is flat from 4 to 16 threads: it is
///   bandwidth-bound, so extra threads buy nothing.
/// * On an aarch64 host with 10 Cortex-X925 plus 10 Cortex-A725 cores (20
///   logical cores, no SMT) a small model peaks at 16 threads, 24% above 8,
///   while 20 threads (every logical core) is 11% below that peak.
///
/// The three hosts with measured curves want three different counts (12, 8,
/// 16), and each curve has its own ceiling past which the decode step slows
/// down again, so no constant fits them and a count picked from one machine
/// is wrong on the next one. That is why the default stays at 8: it is a
/// guard that keeps the common case off the oversubscribed side of every
/// measured curve, not a claim that 8 is fast anywhere. A machine whose
/// curve peaks elsewhere is served by an explicit `--threads`, which is
/// honoured as-is with no cap.
/// `scripts/thread-sweep.sh` measures the curve on a new host; the entry in
/// `docs/develop/TODO.md` tracks what the policy should be.
pub const DEFAULT_THREAD_CAP: usize = 8;

pub fn resolve_thread_count(requested: usize, available: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        available.clamp(1, DEFAULT_THREAD_CAP)
    }
}

/// Initialize rayon's global thread pool to match the resolved thread
/// count. Idempotent: subsequent calls (or env-var-only setups) silently
/// succeed because `build_global` errors after the first call.
///
/// See the TODO at the top of `src/core/thread_pool.rs` for the rationale
/// of the two-pool model and the preferred direction for unification.
pub fn init_rayon_global_pool(thread_count: usize) {
    let n = thread_count.max(1);
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global();
}

pub fn inference_step_budget(prompt_tokens: usize, max_tokens: usize, bench: bool) -> usize {
    prompt_tokens
        + if bench {
            max_tokens
        } else {
            max_tokens.saturating_sub(1)
        }
}

pub fn per_second(count: usize, elapsed: Duration) -> f64 {
    let seconds = elapsed.as_secs_f64();
    if seconds > 0.0 {
        count as f64 / seconds
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::{
        resolve_thread_count, validate_unimerge_modes, CliOptions, KvFormat, DEFAULT_THREAD_CAP,
    };

    #[test]
    fn unimerge_rejects_ignored_modes_and_invalid_video_combinations() {
        let mut options = CliOptions::default();
        validate_unimerge_modes(&options).unwrap();
        options.kv_format_explicit = true;
        options.kv_format = KvFormat::F16;
        assert!(validate_unimerge_modes(&options).is_err());
        options.kv_format = KvFormat::F32;
        options.embedding = true;
        assert!(validate_unimerge_modes(&options)
            .unwrap_err()
            .contains("--embedding"));
        options.embedding = false;
        options.image = Some("".into());
        assert!(validate_unimerge_modes(&options)
            .unwrap_err()
            .contains("--image"));
        options.image = None;
        options.video = Some("clip.mp4".into());
        assert!(validate_unimerge_modes(&options)
            .unwrap_err()
            .contains("--mmproj"));
        options.mmproj = Some("mmproj.gguf".into());
        validate_unimerge_modes(&options).unwrap();
        options.image = Some("red.png".into());
        assert!(validate_unimerge_modes(&options).is_err());
        options.video = None;
        options.mtp_draft = Some(2);
        assert!(validate_unimerge_modes(&options).is_err());
        options.image = None;
        validate_unimerge_modes(&options).unwrap();
        options.jev = true;
        assert!(validate_unimerge_modes(&options).is_err());
    }

    /// The cap is a guard, not a tuning constant: an explicit `--threads` is
    /// honoured as-is, so a machine whose curve peaks elsewhere can ask for
    /// it, while the default never oversubscribes a small host.
    #[test]
    fn explicit_threads_are_not_capped() {
        assert_eq!(resolve_thread_count(16, 32), 16);
        assert_eq!(resolve_thread_count(64, 32), 64);
    }

    #[test]
    fn the_default_clamps_to_the_cap_and_to_the_host() {
        assert_eq!(resolve_thread_count(0, 20), DEFAULT_THREAD_CAP);
        assert_eq!(resolve_thread_count(0, 4), 4);
        assert_eq!(resolve_thread_count(0, 0), 1);
    }
}
