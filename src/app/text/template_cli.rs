//! CLI orchestration for text runtimes that use their model's Jinja template.

use crate::app::cli::{resolve_cli_generation_options, resolve_thread_count, CliOptions};
use crate::app::jev::{self, JevInputs};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::models::template_text::{self, PlainTextSink};
use crate::models::translation;
use crate::ops::generation_runtime::{GenerationRequest, RankedSampling, StdoutSink, TextRuntime};
use crate::prompt::jinja::{render_text_conversation, Options};
use std::sync::Arc;
use std::time::Instant;

/// Reject options that would divert this model into a different task backend
/// or that the selected entry point would otherwise ignore.
pub fn validate_template_text_options(arch: &str, options: &CliOptions) -> Result<(), String> {
    validate_options(arch, options)
}

/// The flags this entry point handles.
///
/// `--seed`, `--top-k` and `--top-p` are listed here even though not every template
/// model honors them: the runtime decides, once it is loaded, and a knob it
/// does not honor is an error rather than a silent drop. Deciding it from
/// the architecture instead would be a second allow-list that could
/// disagree with the runtime's own answer.
fn validate_options(arch: &str, options: &CliOptions) -> Result<(), String> {
    let supports_media = template_text::supports_media(arch);
    if let Some(direction) = &options.translate {
        if !translation::supports(arch) {
            return Err(format!("Architecture {arch} does not support --translate"));
        }
        translation::Session::new(
            direction,
            options.latency_mode.as_deref().unwrap_or("native"),
        )?;
        if options.supplied_flags.iter().any(|f| f == "--prompt")
            && options
                .prompt
                .as_deref()
                .is_none_or(|text| text.trim().is_empty() || text.starts_with("--"))
        {
            return Err("--prompt requires text. Use stdin for input starting with --".into());
        }
    }
    if translation::supports(arch) {
        if options.thinking == Some(true) {
            return Err(format!("Architecture {arch} does not support --thinking"));
        }
        if options.invalid_temperature {
            return Err("--temp requires a number".into());
        }
        if options.invalid_repetition_penalty {
            return Err("--repetition-penalty requires a number".into());
        }
    }
    for flag in &options.supplied_flags {
        let common = matches!(
            flag.as_str(),
            "--model"
                | "--threads"
                | "--compute"
                | "--gpu"
                | "--kv-cache"
                | "--prefill-batch-size"
                | "--max-context"
                | "--jinja"
                | "--chat-template-file"
        );
        let for_mode = if options.serve {
            flag == "--serve"
        } else if options.translate.is_some() {
            matches!(
                flag.as_str(),
                "--translate" | "--latency-mode" | "--prompt" | "--max-tokens" | "--n-gen"
            )
        } else if options.jev {
            matches!(
                flag.as_str(),
                "--jev"
                    | "--jev-context"
                    | "--jev-question"
                    | "--jev-option"
                    | "--jev-positive"
                    | "--jev-output"
                    | "--jev-multi"
                    | "--jev-block"
            )
        } else {
            matches!(
                flag.as_str(),
                "--prompt"
                    | "--max-tokens"
                    | "--n-gen"
                    | "--temp"
                    | "--temperature"
                    | "--seed"
                    | "--top-k"
                    | "--top-p"
                    | "--repetition-penalty"
                    | "--thinking"
                    | "--no-thinking"
                    | "--bench"
                    | "--profile"
            )
        };
        let media_flag = supports_media
            && (flag == "--mmproj"
                || (!options.serve
                    && !options.bench
                    && matches!(flag.as_str(), "--image" | "--video")));
        if !common && !for_mode && !media_flag {
            let mode = if options.serve {
                "server mode"
            } else if options.jev {
                "JEV"
            } else {
                "text generation"
            };
            return Err(format!(
                "Architecture {arch} does not support {flag} in {mode}"
            ));
        }
    }
    if supports_media
        && (options.image.is_some() || options.video.is_some())
        && options.mmproj.is_none()
    {
        return Err(format!(
            "Architecture {arch} requires --mmproj for image or video input"
        ));
    }
    if let Some(flag) = &options.invalid_budget_flag {
        return Err(format!("{flag} requires a positive integer"));
    }
    if options.invalid_kv_cache {
        return Err("--kv-cache expects f16 or f32".into());
    }
    if options.seed.is_some_and(|seed| seed < 0) {
        return Err("--seed must be nonnegative".into());
    }
    if options
        .temperature
        .is_some_and(|temp| !temp.is_finite() || temp < 0.0)
    {
        return Err("--temperature must be finite and nonnegative".into());
    }
    if options.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
        return Err("--top-p must be finite and in (0, 1]".into());
    }
    if !options.effective_repetition_penalty().is_finite() {
        return Err("--repetition-penalty must be finite".into());
    }
    if options.translate.is_none()
        && !options.serve
        && !options.jev
        && options.prompt.as_deref().is_none_or(str::is_empty)
    {
        return Err(format!("Architecture {arch} requires a nonempty --prompt for CLI generation; use --jev for scoring or --serve for HTTP"));
    }
    if options.bench
        && (options.jinja || options.chat_template_file.is_some() || options.thinking.is_some())
    {
        return Err("--bench encodes the raw --prompt and cannot be combined with chat template or thinking options".into());
    }
    if options.jev_multi || !options.jev_blocks.is_empty() {
        if options.jev_positive.is_some() {
            return Err("--jev-positive is only supported for single-question scoring".into());
        }
        if options.jev_multi
            && options
                .jev_questions
                .iter()
                .any(|q| q.options.len() % 2 != 0)
        {
            return Err("--jev-multi requires a complete pair of options for each group".into());
        }
        if !options.jev_blocks.is_empty()
            && options.jev_questions.iter().any(|q| !q.options.is_empty())
        {
            return Err(
                "--jev-block scoring requires each --jev-option to follow a --jev-block".into(),
            );
        }
    }
    Ok(())
}

pub fn run_template_text_cli(
    source: Arc<dyn TensorSource>,
    options: &CliOptions,
) -> Result<(), String> {
    let arch = super::text_arch(source.as_ref()).to_owned();
    validate_template_text_options(&arch, options)?;
    let jev = jev::build_jev_inputs(options)?;
    let prefill_batch_size = options.effective_prefill_batch_size()?;
    let policy = options.compute_policy();
    let _scope = policy.configure_cli()?;
    let threads = resolve_thread_count(
        options.threads,
        std::thread::available_parallelism().map_or(1, usize::from),
    );
    crate::app::init_rayon_global_pool(threads);
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })?);
    let template = (!options.bench)
        .then(|| {
            super::runtime::resolve_text_template(
                &arch,
                source.as_ref(),
                &Options {
                    jinja: options.jinja,
                    file: options.chat_template_file.clone(),
                },
            )
        })
        .transpose()?
        .flatten();
    let mmproj = options
        .mmproj
        .as_deref()
        .map(|path| {
            use crate::format::ggufrs::{open_model_source, ComponentRole};
            open_model_source(path, ComponentRole::Mmproj)
                .map(Arc::from)
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    let images = options
        .image
        .as_deref()
        .map(std::fs::read)
        .transpose()
        .map_err(|e| format!("Cannot read image input: {e}"))?
        .into_iter()
        .collect::<Vec<_>>();
    let profile = crate::app::media::video::Profile::for_model(source.as_ref(), &arch);
    let video = options
        .video
        .as_deref()
        .map(|path| crate::app::media::video::decode(path, profile).map(Arc::new))
        .transpose()?;
    let media = crate::app::audio_chat::Media {
        audio: &[],
        images: &images,
        video: video.as_ref(),
    };
    let adapter = template_text::for_arch(&arch).ok_or("Missing template runtime")?;
    let runtime_options = super::RuntimeOptions::from_model(
        source.clone(),
        Arc::new(ComputePool::new(threads)),
        tokenizer.clone(),
    )
    .with_compute(policy)
    .with_kv_format(options.kv_format)
    .with_threads(threads)
    .with_max_context(options.effective_max_context())
    .with_prefill_batch_size(prefill_batch_size)
    .with_mmproj(mmproj);
    let mut runtime = super::build_text_runtime(&arch, runtime_options)?;
    if let Some(direction) = &options.translate {
        use std::io::{BufRead, Write};
        let mut session = translation::Session::new(
            direction,
            options.latency_mode.as_deref().unwrap_or("native"),
        )?;
        let template = template
            .as_ref()
            .ok_or("translation requires a chat template")?;
        let limit = options.max_tokens.unwrap_or(translation::MAX_TOKENS);
        let mut out = std::io::stdout().lock();
        let mut emit = |chunk: Option<&str>| -> Result<(), String> {
            if let Some(event) =
                session.translate(chunk, runtime.as_mut(), &tokenizer, template, limit)?
            {
                serde_json::to_writer(&mut out, &event).map_err(|e| e.to_string())?;
                writeln!(out)
                    .and_then(|_| out.flush())
                    .map_err(|e| e.to_string())?;
            }
            Ok(())
        };
        if let Some(prompt) = &options.prompt {
            emit(Some(prompt))?;
        } else {
            for line in std::io::stdin().lock().lines() {
                emit(Some(&line.map_err(|e| e.to_string())?))?;
            }
        }
        return emit(None);
    }
    if let Some(inputs) = jev {
        let template = template.as_ref().ok_or("JEV requires a chat template")?;
        if !images.is_empty() || video.is_some() {
            use crate::app::audio_chat;
            return match inputs {
                JevInputs::Single {
                    context,
                    questions,
                    positive,
                } => {
                    let results = audio_chat::score(
                        profile,
                        runtime.as_mut(),
                        &tokenizer,
                        template,
                        media,
                        &context,
                        &questions,
                        positive.as_deref(),
                    )?;
                    jev::single::print_results(&results, options.jev_output_json)
                }
                JevInputs::Grouped {
                    context,
                    questions,
                    mode,
                } => {
                    let results = audio_chat::score_grouped(
                        profile,
                        source,
                        runtime.as_mut(),
                        &tokenizer,
                        template,
                        media,
                        &context,
                        &questions,
                        mode,
                    )?;
                    jev::grouped::print_grouped_results(&results, options.jev_output_json)
                }
            };
        }
        let mut scorer = jev::TemplateScorer::new(runtime.as_mut(), &tokenizer, template)?;
        return match inputs {
            JevInputs::Single {
                context,
                questions,
                positive,
            } => {
                let prepared = jev::prepare_jev_questions(&questions, positive.as_deref())?;
                let results = scorer.score(&context, &prepared, options.jev_output_json)?;
                jev::single::print_results(&results, options.jev_output_json)
            }
            JevInputs::Grouped {
                context,
                questions,
                mode,
            } => {
                let prepared = jev::prepare_jev_grouped_questions(&questions, mode)?;
                let results =
                    scorer.score_grouped(source, &context, &prepared, options.jev_output_json)?;
                jev::grouped::print_grouped_results(&results, options.jev_output_json)
            }
        };
    }

    let prompt = options.prompt.as_deref().ok_or("--prompt is required")?;
    let tokens = if let Some(template) = template.as_ref() {
        if adapter.supports_media() {
            adapter.render_single(
                &tokenizer,
                template,
                None,
                prompt,
                images.len(),
                video.is_some(),
                options.thinking,
            )?
        } else {
            render_text_conversation(
                tokenizer.as_ref(),
                template,
                None,
                prompt,
                Some(options.thinking.unwrap_or(false)),
            )?
        }
    } else {
        tokenizer.encode(
            prompt,
            EncodeOptions {
                add_special: true,
                parse_special: true,
            },
        )
    };
    let mut request = cli_generation_request(tokens, options, runtime.as_ref())?;
    request.images = images;
    request.video = video;
    if translation::supports(&arch) {
        request.sampling.temperature = options.temperature.unwrap_or(translation::TEMPERATURE);
        request.sampling.repetition_penalty =
            options.repetition_penalty.unwrap_or(translation::PENALTY);
    }
    let started = Instant::now();
    let generated =
        if let Some(parser) = template.as_ref().and_then(|_| adapter.plain_text_parser()) {
            let mut stdout = StdoutSink;
            let mut sink = PlainTextSink::new(parser, &mut stdout);
            let generated = runtime.generate(&request, &mut sink)?;
            sink.finish()?;
            generated
        } else {
            runtime.generate(&request, &mut StdoutSink)?
        };
    println!();
    if options.bench || options.profile {
        eprintln!(
            "{arch}: {} prompt, {} generated tokens in {:.3}s",
            request.token_ids.len(),
            generated.token_ids.len(),
            started.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

/// All runtime-backed CLI text paths resolve overrides after loading the
/// runtime, using the same capability that the HTTP backend records.
pub(crate) fn cli_generation_request(
    tokens: Vec<u32>,
    options: &CliOptions,
    runtime: &dyn TextRuntime,
) -> Result<GenerationRequest, String> {
    let (max_tokens, temperature) = resolve_cli_generation_options(options);
    let mut request = GenerationRequest::new(tokens, max_tokens);
    request.sampling.temperature = temperature;
    request.sampling.repetition_penalty = options.effective_repetition_penalty();
    apply_ranked_sampling(
        &mut request,
        options,
        runtime.ranked_sampling(),
        runtime.arch(),
    )?;
    Ok(request)
}

/// Direct decoders and the REPL have no per-request sampling interface.
pub fn validate_direct_sampling(options: &CliOptions, arch: &str) -> Result<(), String> {
    validate_ranked_sampling(options, RankedSampling::NONE, arch)
}

fn validate_ranked_sampling(
    options: &CliOptions,
    ranked: RankedSampling,
    arch: &str,
) -> Result<(), String> {
    for (flag, supplied, supported) in [
        ("--top-k", options.top_k.is_some(), ranked.top_k.is_some()),
        ("--top-p", options.top_p.is_some(), ranked.top_p.is_some()),
        ("--seed", options.seed.is_some(), ranked.seed),
    ] {
        if supplied && !supported {
            return Err(format!("{flag} is not supported by {arch}"));
        }
    }
    Ok(())
}

/// Apply only overrides that reach the sampler. Omission preserves the
/// runtime's defaults, including an absent seed rather than a fixed zero.
pub(crate) fn apply_ranked_sampling(
    request: &mut GenerationRequest,
    options: &CliOptions,
    ranked: RankedSampling,
    arch: &str,
) -> Result<(), String> {
    validate_ranked_sampling(options, ranked, arch)?;
    if let Some(top_k) = options.top_k.or(ranked.top_k) {
        request.sampling.top_k = top_k;
    }
    if let Some(top_p) = options.top_p {
        request.sampling.top_p = Some(f64::from(top_p));
    }
    if let Some(seed) = options.seed {
        request.sampling.seed =
            Some(u64::try_from(seed).map_err(|_| "--seed must be nonnegative")?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachments_require_a_projector_and_a_media_runtime() {
        for flag in ["--image", "--video"] {
            let argv = [
                "rmi",
                "--model",
                "text.gguf",
                "--prompt",
                "describe",
                flag,
                "media",
                "--mmproj",
                "vision.gguf",
            ]
            .map(str::to_owned);
            let options = crate::app::parse_cli_options(&argv).unwrap();
            validate_template_text_options(crate::models::muse_glimmer::ARCH, &options).unwrap();
            assert!(validate_template_text_options("minicpm5_moe", &options).is_err());
            let missing = crate::app::parse_cli_options(&argv[..7]).unwrap();
            assert!(
                validate_template_text_options(crate::models::muse_glimmer::ARCH, &missing)
                    .unwrap_err()
                    .contains("--mmproj")
            );
        }
    }

    #[test]
    fn ranked_sampling_is_only_for_generation() {
        for (args, ok) in [
            (
                &["--prompt", "A", "--top-k", "25", "--top-p", "0.94"][..],
                true,
            ),
            (&["--prompt", "A", "--top-k", "0"][..], true),
            (&["--prompt", "A", "--top-p", "NaN"][..], false),
            (&["--prompt", "A", "--top-p", "0"][..], false),
            (&["--prompt", "A", "--seed", "0"][..], true),
            (&["--prompt", "A", "--seed", "-1"][..], false),
            (&["--jev", "--seed", "7"][..], false),
            (&["--serve", "--seed", "7"][..], false),
            (&["--jev", "--top-k", "32"][..], false),
            (&["--serve", "--top-k", "32"][..], false),
        ] {
            let argv = ["rmi", "--model", "model.gguf"]
                .into_iter()
                .chain(args.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let options = crate::app::parse_cli_options(&argv).unwrap();
            assert_eq!(validate_options("ranked", &options).is_ok(), ok, "{args:?}");
            // The architecture no longer decides the sampling knobs -- the
            // runtime does, once it is loaded -- but the mode still does.
            let other_ok = if options.jev || options.serve {
                false
            } else {
                ok
            };
            assert_eq!(
                validate_template_text_options("other", &options).is_ok(),
                other_ok,
                "{args:?}"
            );
        }
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn cli_seed_replays_the_sampler_per_request_and_omission_keeps_model_defaults() {
        use crate::app::text::build_text_runtime;
        use crate::models::minicpm5_moe::{tests::runtime_options, ARCH};
        use crate::ops::generation_runtime::CollectSink;

        // Uniform logits and a five-token nucleus keep EOS out of the draw.
        // Use the same loaded runtime across requests, as the server does.
        let mut runtime = build_text_runtime(ARCH, runtime_options(1, Some(0.4))).unwrap();
        let mut run = |seed: Option<u64>| {
            let mut args = ["rmi", "--prompt", "a", "--max-tokens", "8", "--temp", "1"]
                .map(str::to_owned)
                .to_vec();
            if let Some(seed) = seed {
                args.extend(["--seed".into(), seed.to_string()]);
            }
            let options = crate::app::parse_cli_options(&args).unwrap();
            let request = cli_generation_request(vec![0], &options, runtime.as_ref()).unwrap();
            assert_eq!(request.sampling.seed, seed);
            assert_eq!(request.sampling.top_k, 0);
            assert_eq!(request.sampling.top_p, None);
            assert_eq!(request.sampling.temperature, 1.0);
            let tokens = runtime
                .generate(&request, &mut CollectSink::default())
                .unwrap()
                .token_ids;
            assert_eq!(tokens.len(), 8);
            assert!(tokens.iter().all(|&id| id < 5));
            tokens
        };
        let first = run(Some(0));
        assert_ne!(first, run(Some(42)));
        run(None);
        assert_eq!(first, run(Some(0)));
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn chat_runtime_checks_seed_even_without_template_cli_prevalidation() {
        let runtime = crate::models::minicpm5_moe::tests::runtime_options(1, None);
        let cli = CliOptions {
            seed: Some(-1),
            max_tokens: Some(1),
            ..CliOptions::default()
        };
        let error = crate::app::text::run_chat_runtime_with_options(
            runtime,
            "a",
            None,
            &cli,
            &Options::default(),
        )
        .unwrap_err();
        assert_eq!(error, "--seed must be nonnegative");
    }

    #[test]
    fn seed_does_not_require_top_k_or_top_p_support() {
        let ranked = RankedSampling {
            seed: true,
            ..RankedSampling::NONE
        };
        for seed in [None, Some(0), Some(42), Some(i64::MAX)] {
            let options = CliOptions {
                seed,
                ..CliOptions::default()
            };
            let mut request = GenerationRequest::new(vec![1], 2);
            apply_ranked_sampling(&mut request, &options, ranked, "test").unwrap();
            assert_eq!(request.sampling.seed, seed.map(|s| s as u64));
            assert_eq!(request.sampling.top_k, 1);
            assert_eq!(request.sampling.top_p, None);
        }
        let options = CliOptions {
            seed: Some(-1),
            ..CliOptions::default()
        };
        let mut request = GenerationRequest::new(vec![1], 2);
        assert_eq!(
            apply_ranked_sampling(&mut request, &options, ranked, "test").unwrap_err(),
            "--seed must be nonnegative"
        );
    }

    /// The runtime's capability decides, and a knob it does not honor is an
    /// error rather than a silent drop.
    #[test]
    fn ranked_sampling_follows_the_runtime_capability() {
        let argv = [
            "rmi",
            "--model",
            "model.gguf",
            "--prompt",
            "A",
            "--top-k",
            "25",
            "--top-p",
            "0.94",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
        let options = crate::app::parse_cli_options(&argv).unwrap();

        // A runtime that honors both passes them through.
        let mut request = GenerationRequest::new(vec![0], 1);
        apply_ranked_sampling(
            &mut request,
            &options,
            RankedSampling {
                top_k: Some(0),
                top_p: Some(0.25),
                seed: true,
            },
            "arch",
        )
        .unwrap();
        assert_eq!(request.sampling.top_k, 25);
        // The CLI carries top_p as f32, so the value is the f32 one.
        assert!(
            (request.sampling.top_p.unwrap() - 0.94).abs() < 1e-6,
            "{:?}",
            request.sampling.top_p
        );

        // A runtime that honors neither rejects them.
        let mut request = GenerationRequest::new(vec![0], 1);
        let error = apply_ranked_sampling(&mut request, &options, RankedSampling::NONE, "arch")
            .unwrap_err();
        assert!(error.contains("--top-k"), "{error}");

        let options = crate::app::parse_cli_options(&argv[..5]).unwrap();
        for (default, expected) in [(Some(0), 0), (Some(19), 19), (None, 1)] {
            let mut request = GenerationRequest::new(vec![0], 1);
            apply_ranked_sampling(
                &mut request,
                &options,
                RankedSampling {
                    top_k: default,
                    ..RankedSampling::NONE
                },
                "arch",
            )
            .unwrap();
            assert_eq!(request.sampling.top_k, expected);
        }
    }

    #[test]
    fn template_text_cli_rejects_unhandled_options() {
        let arch = "template-text";
        for (args, expected) in [
            (&[][..], "nonempty --prompt"),
            (&["--prompt", "x", "--dump-logits"][..], "--dump-logits"),
            (
                &["--prompt", "x", "--kv-cache", "q8_0"][..],
                "--kv-cache expects",
            ),
            (
                &["--prompt", "x", "--bench", "--thinking"][..],
                "raw --prompt",
            ),
            (&["--mmproj", "missing.gguf"][..], "--mmproj"),
            (&["--prompt", "x", "--mtp-draft", "2"][..], "--mtp-draft"),
            (&["--serve", "--embedding"][..], "--embedding"),
            (
                &["--serve", "--audio-mmproj", "missing.gguf"][..],
                "--audio-mmproj",
            ),
            (&["--jev", "--image", "missing.png"][..], "--image"),
        ] {
            let args = ["rmi", "--model", "model.gguf"]
                .into_iter()
                .chain(args.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let options = crate::app::parse_cli_options(&args).unwrap();
            let error = validate_template_text_options(arch, &options).unwrap_err();
            assert!(error.contains(expected), "{error}");
        }
    }
}
