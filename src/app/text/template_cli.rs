//! CLI orchestration for text runtimes that use their model's Jinja template.

use crate::app::cli::{resolve_cli_generation_options, resolve_thread_count, CliOptions};
use crate::app::jev::{self, JevInputs};
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::ops::generation_runtime::{GenerationRequest, StdoutSink};
use crate::prompt::jinja::{render_text_conversation, Options};
use std::sync::Arc;
use std::time::Instant;

/// Reject options that would divert this model into a different task backend
/// or that the selected entry point would otherwise ignore.
pub fn validate_template_text_options(arch: &str, options: &CliOptions) -> Result<(), String> {
    validate_options(
        arch,
        options,
        crate::models::template_text::supports_ranked_sampling(arch),
    )
}

fn validate_options(arch: &str, options: &CliOptions, ranked: bool) -> Result<(), String> {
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
                    | "--repetition-penalty"
                    | "--thinking"
                    | "--no-thinking"
                    | "--bench"
                    | "--profile"
            ) || (ranked && matches!(flag.as_str(), "--top-k" | "--top-p"))
        };
        if !common && !for_mode {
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
    if !options.serve && !options.jev && options.prompt.as_deref().is_none_or(str::is_empty) {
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
    let arch = crate::app::arch_of(source.as_ref());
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
    let runtime_options = super::RuntimeOptions::from_model(
        source.clone(),
        Arc::new(ComputePool::new(threads)),
        tokenizer.clone(),
    )
    .with_compute(policy)
    .with_kv_format(options.kv_format)
    .with_threads(threads)
    .with_max_context(options.effective_max_context())
    .with_prefill_batch_size(prefill_batch_size);
    let mut runtime = super::build_text_runtime(&arch, runtime_options)?;
    if let Some(inputs) = jev {
        let mut scorer = jev::TemplateScorer::new(
            runtime.as_mut(),
            &tokenizer,
            template.as_ref().ok_or("JEV requires a chat template")?,
        )?;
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
        render_text_conversation(
            tokenizer.as_ref(),
            template,
            None,
            prompt,
            Some(options.thinking.unwrap_or(false)),
        )?
    } else {
        tokenizer.encode(
            prompt,
            EncodeOptions {
                add_special: true,
                parse_special: true,
            },
        )
    };
    let (max_tokens, temperature) = resolve_cli_generation_options(options);
    let mut request = GenerationRequest::new(tokens, max_tokens);
    request.sampling.temperature = temperature;
    if crate::models::template_text::supports_ranked_sampling(&arch) {
        request.sampling.top_k = options.top_k.unwrap_or(0);
        request.sampling.top_p = options.top_p.map(f64::from);
    }
    request.sampling.repetition_penalty = options.effective_repetition_penalty();
    request.sampling.seed = options
        .seed
        .map(|seed| u64::try_from(seed).map_err(|_| "--seed must be nonnegative"))
        .transpose()?;
    let started = Instant::now();
    let generated = runtime.generate(&request, &mut StdoutSink)?;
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

#[cfg(test)]
mod tests {
    use super::*;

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
            (&["--jev", "--top-k", "32"][..], false),
            (&["--serve", "--top-k", "32"][..], false),
        ] {
            let argv = ["rmi", "--model", "model.gguf"]
                .into_iter()
                .chain(args.iter().copied())
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let options = crate::app::parse_cli_options(&argv).unwrap();
            assert_eq!(
                validate_options("ranked", &options, true).is_ok(),
                ok,
                "{args:?}"
            );
            assert!(validate_template_text_options("other", &options).is_err());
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
