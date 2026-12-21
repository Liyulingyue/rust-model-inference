use super::types::{JevMode, JevQuestionInput, JevResult};
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use crate::prompt::{append_qwen_assistant_prefix, append_qwen_message_tokens};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Architectures `--jev --image` accepts. The HTTP `/v1/jev/image` endpoints
/// dispatch on the same set via [`image_supported_arch`], so a model that can be
/// scored over HTTP can also be scored from the CLI.
///
/// `qwen35moe` (MiniCPM-V 4.7 35B-A3B) rides the same `minicpmv4_7` projector
/// as `qwen35` and its text tower loads through the same `Qwen35Model`, so it
/// needs no separate scorer. It was missing here while the plain multimodal
/// gate already accepted it, which left 35B-A3B able to chat but not score.
const IMAGE_JEV_ARCHES: [&str; 9] = [
    "sensenova_loop",
    "edgeinstant",
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "qwen3",
    "qwen3vl",
    "qwen3vlmoe",
    "mage_vl",
];

pub fn image_supported_arch(arch: &str) -> bool {
    IMAGE_JEV_ARCHES.contains(&arch)
}

/// Single forward-pass JEV scorer that returns the structured
/// `Vec<JevResult>` instead of printing to stdout. The HTTP server
/// (`POST /v1/jev/score`) uses this to wrap results in a JSON
/// response; the CLI's `--jev` mode still goes through
/// [`run_jev_decision`] which calls this and then formats output.
pub fn run_jev_decision_data(
    source: Arc<dyn TensorSource>,
    context: &str,
    questions: &[JevQuestionInput],
    positive: Option<&str>,
    n_threads_arg: usize,
    prefill_batch_size: usize,
    jinja: crate::prompt::jinja::Options,
    max_context: usize,
) -> Result<Vec<JevResult>, String> {
    run_jev_decision_data_with_image(
        source,
        context,
        questions,
        positive,
        n_threads_arg,
        prefill_batch_size,
        None,
        None,
        jinja,
        max_context,
    )
}

fn run_jev_decision_data_with_image(
    source: Arc<dyn TensorSource>,
    context: &str,
    questions: &[JevQuestionInput],
    positive: Option<&str>,
    n_threads_arg: usize,
    prefill_batch_size: usize,
    mmproj_path: Option<&Path>,
    image_path: Option<&Path>,
    jinja: crate::prompt::jinja::Options,
    max_context: usize,
) -> Result<Vec<JevResult>, String> {
    let prepared = prepare_jev_questions(questions, positive)?;

    let arch = source
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .unwrap_or_default();
    eprintln!("JEV: arch = {:?}", arch);
    if image_path.is_some() && !image_supported_arch(&arch) {
        return Err(format!(
            "--jev --image is not supported for architecture {arch:?} \
             (supported: {})",
            IMAGE_JEV_ARCHES.join(" / ")
        ));
    }

    match &*arch {
        // `qwen2` covers both Qwen2 (base, ChatML-style since Qwen2.5) and
        // Qwen2.5-Instruct — both surface `<|im_start|>`/`<|im_end|>` markers
        // in the tokenizer, so the Qwen3 ChatML scorer handles them. Qwen1 /
        // Qwen1.5 use a different newline format and are not in scope; if a
        // user opens such a GGUF with `--jev`, the dispatch will still reach
        // this branch and the special-token lookup will fail loudly.
        "qwen2" | "qwen3" | "qwen3moe" | "minimind2moe" | "qwen3vl" | "qwen3vlmoe" | "mage_vl" => {
            qwen3::run_jev_decision_qwen3(
                source.clone(),
                context,
                &prepared,
                n_threads_arg,
                prefill_batch_size,
                false,
                mmproj_path,
                image_path,
                jinja.clone(),
                max_context,
            )
        }
        // `qwen35moe` shares `qwen35::run_jev_decision_qwen35`: the MoE tower is
        // a `Qwen35Model` with `moe` set, so `run_forward_logits_qwen35_with_batch`
        // and the `minicpmv4_7` projector path are identical. Only the arch
        // string differs.
        "qwen35" | "qwen35moe" | "qwen4exp" | "sensenova_loop" => qwen35::run_jev_decision_qwen35(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            mmproj_path,
            image_path,
            jinja.clone(),
        ),
        // exaone rides the llama trunk (uses_llama_trunk covers it for
        // CLI + HTTP); it was missing here, so `--jev` on an
        // EXAONE GGUF errored out. LlamaJevScorer renders its
        // `[|user|]` template (see llama.rs).
        // `mistral3` rides the llama trunk for `--prompt` /
        // completion; the JEV path uses the same `[INST] … [/INST]`
        // template that `llama::JevScorer::build_prompt` emits
        // (per-arch detection: `general.name` contains "mistral" or
        // "ministral"), so routing it through the llama scorer is
        // exact. See `tests/ministral3_3b_jev.rs` for the JEV smoke
        // pin.
        "llama" | "k2-horizon" | "granite" | "nanbeige" | "qwen2_2" | "phi3" | "exaone"
        | "glm4" | "mistral3" => llama::run_jev_decision_llama(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "gemma4" => gemma4::run_jev_decision_gemma4(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "lfm2" => lfm2::run_jev_decision_lfm2(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "lfm25" => lfm25::run_jev_decision_lfm25(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "aion_instruct" => {
            let mut scorer = super::aion::AionScorer::new(
                source.clone(),
                n_threads_arg,
                prefill_batch_size,
                max_context,
                &jinja,
            )?;
            run_jev_decision_core(context, &prepared, false, &mut scorer)
        }
        crate::models::inkling2::ARCH | crate::models::inkling2::LEGACY_ARCH => {
            let mut scorer = super::inkling2::InklingScorer::new(
                source.clone(),
                n_threads_arg,
                prefill_batch_size,
                max_context,
                &jinja,
            )?;
            run_jev_decision_core(context, &prepared, false, &mut scorer)
        }
        "lfm3" => lfm3::run_jev_decision_lfm3(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "lfm2moe" => lfm2moe::run_jev_decision_lfm2moe(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "spark2_5" => spark::run_jev_decision_spark(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "nemotron_h" | "nemotron_h_moe" => nemotron_h::run_jev_decision_nemotron_h(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "falcon-h1" => falcon_h1::run_jev_decision_falcon_h1(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "hunyuan-dense" => hunyuan::run_jev_decision_hunyuan(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "mellum" => mellum::run_jev_decision_mellum(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        "dory" => dory::run_jev_decision_dory(
            source.clone(),
            context,
            &prepared,
            n_threads_arg,
            prefill_batch_size,
            false,
            jinja.clone(),
        ),
        // `hy_v3` has no JEV entry point: `HyV3TextRuntime` exposes
        // `generate()` only, so there are no logits to score options with.
        // (Note it is *not* because the model lacks a decision head —
        // `hunyuan-dense` is JEV-scored from ordinary LM logits.) Rejecting
        // explicitly beats "not yet supported", which would imply a JEV path
        // is planned for it.
        "hy_v3" => Err("--jev is not implemented for architecture \"hy_v3\": \
             the hy_v3 text runtime exposes generate() only and has no logits entry point"
            .into()),
        other => Err(format!(
            "--jev is not yet supported for architecture {:?}; \
             currently supported: qwen3 / qwen3vl / qwen35 / \
             llama / k2-horizon / granite / nanbeige / qwen2_2 / glm4 / \
             gemma4 / lfm2 / lfm25 / mellum / spark2_5 / hunyuan-dense / \
             nemotron_h / exaone / mistral3 / falcon-h1 / dory",
            other
        )),
    }
}

pub fn run_jev_decision(
    source: Arc<dyn TensorSource>,
    context: &str,
    questions: &[JevQuestionInput],
    positive: Option<&str>,
    n_threads_arg: usize,
    prefill_batch_size: usize,
    output_json: bool,
    mmproj_path: Option<&Path>,
    image_path: Option<&Path>,
    jinja: crate::prompt::jinja::Options,
    max_context: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let results = run_jev_decision_data_with_image(
        source.clone(),
        context,
        questions,
        positive,
        n_threads_arg,
        prefill_batch_size,
        mmproj_path,
        image_path,
        jinja,
        max_context,
    )?;

    print_results(&results, output_json)?;
    let total_ms = t0.elapsed().as_millis();
    eprintln!("\nJEV total: {} ms ({} questions)", total_ms, results.len());
    Ok(())
}

pub(crate) fn print_results(results: &[JevResult], output_json: bool) -> Result<(), String> {
    if output_json {
        for r in results {
            let line = serde_json::to_string(r).map_err(|e| format!("json encode: {e}"))?;
            println!("{}", line);
        }
    } else if results.len() == 1 {
        let r = &results[0];
        println!("\n--- JEV decision ---");
        match r.mode {
            JevMode::Choice => {
                println!("choice: {}", r.choice_label.as_deref().unwrap_or("?"));
                println!("probabilities:");
                for (i, p) in r.probabilities.iter().enumerate() {
                    println!("  {}: {:.4}", r.labels[i], p);
                }
            }
            JevMode::Binary => {
                println!("choice: {}", r.choice_label.as_deref().unwrap_or("?"));
                println!(
                    "probability ({}): {:.4}",
                    r.positive_label.unwrap_or('?'),
                    r.probability_positive.unwrap_or(0.0)
                );
            }
            JevMode::Score => {
                println!("score: {:.4}", r.score.unwrap_or(0.0));
                println!("breakdown:");
                for (i, p) in r.probabilities.iter().enumerate() {
                    println!(
                        "  {}: {:.4} × {} = {:.4}",
                        r.labels[i],
                        p,
                        r.values[i],
                        p * r.values[i]
                    );
                }
            }
            JevMode::MultiSelect | JevMode::BlockChoice => {
                return Err(
                    "Grouped modes (MultiSelect/BlockChoice) use run_jev_grouped_decision, not run_jev_decision"
                        .into(),
                );
            }
        }
        println!(
            "confidence: {:.4} | entropy: {:.4} | margin: {:.4}",
            r.confidence, r.entropy, r.margin
        );
        println!("prefill: {} ms", r.prefill_ms);
    } else {
        println!("\n--- JEV decisions ({} questions) ---", results.len());
        for (qi, r) in results.iter().enumerate() {
            println!("\nQ{}: {}", qi + 1, r.question);
            match r.mode {
                JevMode::Choice => {
                    println!("  choice: {}", r.choice_label.as_deref().unwrap_or("?"));
                    for (i, p) in r.probabilities.iter().enumerate() {
                        println!("    {}: {:.4}", r.labels[i], p);
                    }
                }
                JevMode::Binary => {
                    println!("  choice: {}", r.choice_label.as_deref().unwrap_or("?"));
                    println!(
                        "  P({}): {:.4}",
                        r.positive_label.unwrap_or('?'),
                        r.probability_positive.unwrap_or(0.0)
                    );
                }
                JevMode::Score => {
                    println!("  score: {:.4}", r.score.unwrap_or(0.0));
                }
                JevMode::MultiSelect | JevMode::BlockChoice => {
                    return Err(
                        "Grouped modes (MultiSelect/BlockChoice) use run_jev_grouped_decision, not run_jev_decision"
                            .into(),
                    );
                }
            }
            println!(
                "  confidence: {:.4} | entropy: {:.4} | margin: {:.4}",
                r.confidence, r.entropy, r.margin
            );
        }
    }

    Ok(())
}

pub fn prepare_jev_questions(
    questions: &[JevQuestionInput],
    positive: Option<&str>,
) -> Result<Vec<PreparedQuestion>, String> {
    if questions.is_empty() {
        return Err("--jev requires at least one --jev-question".into());
    }
    let mut per_question = Vec::with_capacity(questions.len());
    for q in questions {
        if q.options.len() < 2 {
            return Err(format!(
                "Question {:?} requires at least 2 --jev-option values",
                q.text
            ));
        }
        let has_colon = q.options.iter().any(|opt| opt.contains(':'));
        let mode = if has_colon {
            JevMode::Score
        } else if q.options.len() == 2 && positive.is_some() {
            JevMode::Binary
        } else {
            JevMode::Choice
        };
        // A choice question with more candidates than one pass can carry is
        // scored in groups (see `JEV_LABELS_PER_PASS`). A score question is
        // not: its result is a weighted sum over *every* candidate, and the
        // grouped form does not reproduce that sum.
        let limit = match mode {
            JevMode::Choice => JEV_MAX_CARDINALITY,
            _ => JEV_LABELS_PER_PASS,
        };
        if q.options.len() > limit {
            let reason = match mode {
                JevMode::Choice => format!("JEV supports at most {JEV_MAX_CARDINALITY} candidates"),
                _ => format!(
                    "score-mode JEV supports at most {JEV_LABELS_PER_PASS} candidates, because its \
                     result is a weighted sum over every candidate"
                ),
            };
            return Err(format!(
                "Question {:?} has {} options; {reason}",
                q.text,
                q.options.len()
            ));
        }
        let mut descriptions = Vec::with_capacity(q.options.len());
        let mut values = Vec::with_capacity(q.options.len());
        for opt in &q.options {
            if mode == JevMode::Score {
                let (desc, val) = opt.rsplit_once(':').ok_or_else(|| {
                    format!("Score option \"{}\" must be \"description:value\"", opt)
                })?;
                let v: f32 = val
                    .parse()
                    .map_err(|e| format!("Score value {:?} is not a float: {}", val, e))?;
                descriptions.push(desc.to_string());
                values.push(v);
            } else {
                descriptions.push(opt.clone());
                values.push(0.0);
            }
        }
        let positive_label = if mode == JevMode::Binary {
            let p = positive.unwrap().to_string();
            let pch = p.chars().next().unwrap_or('A').to_ascii_uppercase();
            if !('A'..='Z').contains(&pch) {
                return Err(format!(
                    "--jev-positive must be a single letter A..Z, got {:?}",
                    p
                ));
            }
            Some(pch)
        } else {
            None
        };
        per_question.push(PreparedQuestion {
            mode,
            text: q.text.clone(),
            descriptions,
            values,
            positive_label,
        });
    }
    Ok(per_question)
}

pub(crate) mod dory;
pub(crate) mod falcon_h1;
pub(crate) mod gemma4;
pub(crate) mod hunyuan;
pub(crate) mod lfm2;
pub(crate) mod lfm25;
pub(crate) mod lfm2moe;
pub(crate) mod lfm3;
pub(crate) mod llama;
pub(crate) mod mellum;
pub(crate) mod nemotron_h;
pub(crate) mod qwen3;
pub(crate) mod qwen35;
pub(crate) mod spark;

pub(crate) fn verify_label_tokens_single(tokenizer: &BPETokenizer) -> Result<(), String> {
    for label_char in b'A'..=b'Z' {
        let label_text = (label_char as char).to_string();
        let label_enc = tokenizer.encode(
            &label_text,
            EncodeOptions {
                add_special: false,
                parse_special: false,
            },
        );
        if label_enc.len() != 1 {
            return Err(format!(
                "Label \"{}\" tokenizes to {} tokens; the tokenizer must encode A..Z as single tokens",
                label_text, label_enc.len()
            ));
        }
    }
    Ok(())
}

pub fn jev_system_prompt(mode: JevMode) -> &'static str {
    match mode {
        JevMode::Score => {
            "Score the situation using the supplied context and numeric candidates. \
                           Reply with only its letter label."
        }
        JevMode::Choice | JevMode::Binary => {
            "Answer the question using the supplied context and candidate answers. \
              Select the single best answer. Reply with only its letter label."
        }
        JevMode::MultiSelect | JevMode::BlockChoice => {
            // Grouped modes use the per-group scoring style — the
            // runner enumerates the candidate set per question so the
            // exact wording is per-arch (handled inside the grouped
            // payload builders below).
            "Answer the question using the supplied context and candidate answers. \
              Reply with the relevant labels."
        }
    }
}

/// Allocates the A..Z letter labels for `q`'s candidates. Returns
/// `vec![]` for an empty question so callers can `is_empty()` to
/// distinguish "no candidates" from a build error.
pub(crate) fn jev_labels(q: &PreparedQuestion) -> Vec<char> {
    (b'A'..=(b'A' + q.descriptions.len() as u8 - 1))
        .map(|b| b as char)
        .collect()
}

/// Renders the JEV JSON payload (context + question + candidates)
/// for embedding in the per-arch chat template. Used by every
/// per-arch `run_jev_decision_*` so the JSON shape stays in sync.
pub fn jev_payload_json(context: &str, q: &PreparedQuestion) -> Result<String, String> {
    // Kept public so the HTTP multimodal endpoints render the same bytes as
    // the CLI scorer; `serde_json::json!` keys in a different order, which
    // shifts the token ids and moves the label logits.
    let labels = jev_labels(q);
    let mut payload = String::from("{\"context\": ");
    payload.push_str(&serde_json::to_string(context).map_err(|e| format!("context json: {e}"))?);
    payload.push_str(", \"question\": ");
    payload.push_str(&serde_json::to_string(&q.text).map_err(|e| format!("question json: {e}"))?);
    payload.push_str(", \"candidates\": {");
    for (i, (label_char, desc)) in labels.iter().zip(q.descriptions.iter()).enumerate() {
        if i > 0 {
            payload.push(',');
        }
        payload.push('"');
        payload.push(*label_char);
        payload.push_str("\": ");
        payload.push_str(&serde_json::to_string(desc).map_err(|e| format!("desc json: {e}"))?);
    }
    payload.push_str("}}");
    Ok(payload)
}

pub(crate) fn build_jev_prompt(
    tokenizer: &BPETokenizer,
    context: &str,
    q: &PreparedQuestion,
    _output_json: bool,
    jinja: Option<&crate::prompt::jinja::JinjaChatTemplate>,
) -> Result<(Vec<u32>, String), String> {
    let system = jev_system_prompt(q.mode);
    let _labels = jev_labels(q);
    let payload = jev_payload_json(context, q)?;
    // `--jinja` renders the model's own template. JEV opens the assistant
    // turn so the next token is the decision being scored, i.e.
    // `add_generation_prompt = true` — the same value generation uses.
    if let Some(template) = jinja {
        let ids = crate::prompt::jinja::render_text_conversation(
            tokenizer,
            template,
            Some(system),
            &payload,
            Some(false),
        )?;
        return Ok((ids, payload));
    }

    let mut token_ids = Vec::new();
    append_qwen_message_tokens(
        &mut token_ids,
        tokenizer,
        "system",
        &tokenizer.encode(
            system,
            EncodeOptions {
                add_special: false,
                parse_special: false,
            },
        ),
    )?;
    append_qwen_message_tokens(
        &mut token_ids,
        tokenizer,
        "user",
        &tokenizer.encode(
            &payload,
            EncodeOptions {
                add_special: false,
                parse_special: false,
            },
        ),
    )?;
    append_qwen_assistant_prefix(&mut token_ids, tokenizer, false)?;
    Ok((token_ids, payload))
}

pub(crate) fn print_jev_question(q: &PreparedQuestion, labels: &[char]) {
    eprintln!(
        "\n--- JEV question ({} candidates) ---",
        q.descriptions.len()
    );
    eprintln!("Q: {}", q.text);
    for (i, desc) in q.descriptions.iter().enumerate() {
        if q.mode == JevMode::Score {
            eprintln!("  {}: {} = {}", labels[i], desc, q.values[i]);
        } else {
            eprintln!("  {}: {}", labels[i], desc);
        }
    }
}

pub(crate) fn compute_jev_result(
    q: &PreparedQuestion,
    tokenizer: &BPETokenizer,
    labels: &[char],
    logits: &[f32],
    prefill_ms: u128,
) -> (JevResult, usize) {
    let label_ids: Vec<u32> = labels
        .iter()
        .map(|c| {
            let s = c.to_string();
            tokenizer
                .encode(
                    &s,
                    EncodeOptions {
                        add_special: false,
                        parse_special: false,
                    },
                )
                .into_iter()
                .next()
                .unwrap_or(0)
        })
        .collect();
    let label_logits: Vec<_> = label_ids
        .into_iter()
        .map(|id| logits[id as usize])
        .collect();
    compute_jev_result_from_labels(q, labels, &label_logits, prefill_ms)
}

/// Format JEV results from scores in candidate order. Callers with their own
/// tokenizer resolve single-token labels before using this readout.
pub(crate) fn compute_jev_result_from_labels(
    q: &PreparedQuestion,
    labels: &[char],
    logits: &[f32],
    prefill_ms: u128,
) -> (JevResult, usize) {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut exps: Vec<f32> = logits.iter().map(|&v| (v - max_logit).exp()).collect();
    let sum: f32 = exps.iter().sum();
    for v in exps.iter_mut() {
        *v /= sum;
    }

    let chosen_idx = exps
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);

    let (prob_positive, score) = match q.mode {
        JevMode::Binary => {
            let pos_ch = q.positive_label.unwrap();
            let pos_idx = (pos_ch as u32 - 'A' as u32) as usize;
            let prob = exps[pos_idx];
            (Some(prob), None)
        }
        JevMode::Score => {
            let s: f32 = exps.iter().zip(q.values.iter()).map(|(p, v)| p * v).sum();
            (None, Some(s))
        }
        _ => (None, None),
    };

    let confidence = exps[chosen_idx];

    let entropy: f32 = -exps
        .iter()
        .filter(|p| **p > 0.0)
        .map(|p| p * p.ln())
        .sum::<f32>();

    let mut sorted = exps.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let margin = if sorted.len() >= 2 {
        sorted[0] - sorted[1]
    } else {
        sorted[0]
    };

    (
        JevResult {
            mode: q.mode,
            question: q.text.clone(),
            labels: labels.iter().map(|label| label.to_string()).collect(),
            descriptions: q.descriptions.clone(),
            values: q.values.clone(),
            probabilities: exps,
            choice_label: Some(labels[chosen_idx].to_string()),
            positive_label: q.positive_label,
            probability_positive: prob_positive,
            score,
            confidence,
            entropy,
            margin,
            prefill_ms,
            selected: Vec::new(),
        },
        chosen_idx,
    )
}

pub struct PreparedQuestion {
    pub mode: JevMode,
    pub text: String,
    pub descriptions: Vec<String>,
    pub values: Vec<f32>,
    pub positive_label: Option<char>,
}

/// Per-architecture JEV scorer.
///
/// Each implementation encapsulates:
/// - the per-arch chat template + tokenizer interaction,
/// - the prefill + LM-head forward (session-based for qwen3/qwen35/
///   gemma4/spark, free-function for llama/lfm2/lfm25/lfm2moe/
///   nemotron_h),
/// - tokenizer access for `compute_jev_result` to resolve label
///   tokens.
///
/// `run_jev_decision_core` (defined further down) drives the
/// per-question loop using only this trait surface, so adding a
/// new trunk is a single `JevScorer` impl + one dispatch table
/// entry instead of ~95 lines of copy-pasted boilerplate.
pub(crate) trait JevScorer {
    /// Display name used in `eprintln!("compute pool: {} threads ({})", n, label)`.
    fn scorer_label(&self) -> &'static str;

    /// Build the per-question chat-template token ids for `q`.
    /// Returns the A..Z labels that the prompt encoded + the
    /// token id sequence to feed into `forward_logits`. The
    /// `payload_str` field is the rendered JSON (used by
    /// `print_jev_question` for debug output).
    fn build_prompt(
        &mut self,
        context: &str,
        q: &PreparedQuestion,
    ) -> Result<(Vec<char>, Vec<u32>), String>;

    /// Run the prefill + LM-head forward for a single question,
    /// returning the final logits and the elapsed duration.
    fn forward_logits(
        &mut self,
        token_ids: Vec<u32>,
    ) -> Result<(Vec<f32>, std::time::Duration), String>;

    /// Borrow the tokenizer for `compute_jev_result`.
    fn tokenizer(&self) -> &BPETokenizer;
}

/// Per-question dispatch shared by every `run_jev_decision_*`
/// function. Calls `scorer.build_prompt` for token ids + labels,
/// `scorer.forward_logits` for the prefill, and finally
/// `compute_jev_result` to score the candidate labels. The
/// per-arch code now only owns the scorer construction (see the
/// `run_jev_decision_<arch>` functions below), not the
/// per-question loop.
pub(crate) fn run_jev_decision_core<S: JevScorer>(
    context: &str,
    per_question: &[PreparedQuestion],
    output_json: bool,
    scorer: &mut S,
) -> Result<Vec<JevResult>, String> {
    let mut results: Vec<JevResult> = Vec::with_capacity(per_question.len());
    for q in per_question {
        results.push(score_question(context, q, output_json, scorer)?);
    }
    Ok(results)
}

/// The most candidates one JEV pass can carry.
///
/// The scorer reads one logit per candidate label, and that logit belongs to
/// the label's *first* token, so the labels of one pass have to be pairwise
/// distinguishable by that token. The letters give 26 of them, and
/// relabelling them as numbers does not help: most numbers are not single
/// tokens, and the ones that are share their first token with the smaller
/// numbers (`tests/jev_label_tokens.rs` measures this on the Qwen3
/// tokenizer). A longer candidate set is therefore split into groups of this
/// size instead of being relabelled.
pub(crate) const JEV_LABELS_PER_PASS: usize = 26;

/// The most candidates one JEV question can carry.
///
/// TypeSafe's JEV allows 255 candidates, and that is the target the grouped
/// scoring path exists for.
pub(crate) const JEV_MAX_CARDINALITY: usize = 255;

/// The display labels of `count` candidates.
///
/// Up to 26 candidates the labels are the letters `A..Z` the model is asked
/// to answer with. Above that the letters run out, so the labels are the
/// candidates' positions (`1..=N`): those are *display* labels, not something
/// the model produced -- inside a group the model still answered with a
/// letter.
pub(crate) fn jev_display_labels(count: usize) -> Vec<String> {
    if count <= JEV_LABELS_PER_PASS {
        (0..count)
            .map(|index| ((b'A' + index as u8) as char).to_string())
            .collect()
    } else {
        (1..=count).map(|position| position.to_string()).collect()
    }
}

/// The mixture of the grouped scores.
///
/// `groups` are the per-group probability vectors in candidate order and
/// `weights` the probability of each group in the final pass. The result is
/// the per-candidate probability of the two-stage model: the probability of
/// the group times the probability inside the group.
///
/// The two passes are independent, so this is an approximation rather than an
/// exact posterior -- the final pass only saw the group winners.
fn mix_group_probabilities(groups: &[Vec<f32>], weights: &[f32]) -> Vec<f32> {
    let mut mixed = Vec::new();
    for (group, weight) in groups.iter().zip(weights) {
        mixed.extend(group.iter().map(|probability| weight * probability));
    }
    mixed
}

/// Score one question.
///
/// Up to [`JEV_LABELS_PER_PASS`] candidates are one pass. A longer candidate
/// set is scored in groups (see [`score_in_groups`]).
fn score_question<S: JevScorer>(
    context: &str,
    q: &PreparedQuestion,
    output_json: bool,
    scorer: &mut S,
) -> Result<JevResult, String> {
    if q.descriptions.len() <= JEV_LABELS_PER_PASS {
        return score_one_pass(context, q, output_json, scorer).map(|(result, _)| result);
    }
    score_in_groups(context, q, output_json, scorer)
}

/// One pass over one question: the prompt, the forward, the scoring.
///
/// Returns the result and the index of the chosen candidate.
fn score_one_pass<S: JevScorer>(
    context: &str,
    q: &PreparedQuestion,
    output_json: bool,
    scorer: &mut S,
) -> Result<(JevResult, usize), String> {
    let (labels, token_ids) = scorer.build_prompt(context, q)?;
    if !output_json {
        print_jev_question(q, &labels);
    }
    let (logits, prefill_dur) = scorer.forward_logits(token_ids)?;
    let (result, chosen) = compute_jev_result(
        q,
        scorer.tokenizer(),
        &labels,
        &logits,
        prefill_dur.as_millis(),
    );
    Ok((result, chosen))
}

/// Score a question whose candidate set is longer than one pass can carry.
///
/// The candidates are split into groups of at most [`JEV_LABELS_PER_PASS`];
/// every group is an ordinary JEV question -- same context, same question
/// text, a slice of the candidates -- so the prompt shape, the label set and
/// the logit readout are exactly the ones the short path uses. The group
/// winners then face each other in one more pass.
///
/// The reported probability of a candidate is the product of its probability
/// inside its group and the probability of its group in that final pass.
/// The two passes are independent forward passes, so the product is an
/// approximation, not an exact posterior: the final pass only sees the group
/// winners, so it cannot know how a runner-up inside a losing group compares
/// with the winner of the winning one.
///
/// The answer is the most probable candidate of that mixture, and that is
/// always the winner of one of the groups (inside a group the winner has the
/// largest probability).
fn score_in_groups<S: JevScorer>(
    context: &str,
    q: &PreparedQuestion,
    output_json: bool,
    scorer: &mut S,
) -> Result<JevResult, String> {
    let mut group_probabilities: Vec<Vec<f32>> = Vec::new();
    let mut group_winner: Vec<usize> = Vec::new();
    let mut prefill_ms = 0u128;
    for (index, chunk) in q.descriptions.chunks(JEV_LABELS_PER_PASS).enumerate() {
        let start = index * JEV_LABELS_PER_PASS;
        let group = PreparedQuestion {
            mode: q.mode,
            text: q.text.clone(),
            descriptions: chunk.to_vec(),
            values: q.values[start..start + chunk.len()].to_vec(),
            positive_label: None,
        };
        let (result, chosen) = score_one_pass(context, &group, output_json, scorer)?;
        group_probabilities.push(result.probabilities);
        group_winner.push(start + chosen);
        prefill_ms += result.prefill_ms;
    }

    // The group winners face each other. Their count is smaller than the
    // candidate count, so the recursion terminates.
    let winners: Vec<String> = group_winner
        .iter()
        .map(|index| q.descriptions[*index].clone())
        .collect();
    let values: Vec<f32> = group_winner.iter().map(|index| q.values[*index]).collect();
    let final_question = PreparedQuestion {
        mode: q.mode,
        text: q.text.clone(),
        descriptions: winners,
        values,
        positive_label: None,
    };
    let final_result = score_question(context, &final_question, output_json, scorer)?;

    // The mixture: the probability of the group times the probability inside
    // the group.
    let weights: Vec<f32> = (0..group_probabilities.len())
        .map(|group| final_result.probabilities[group])
        .collect();
    let probabilities = mix_group_probabilities(&group_probabilities, &weights);

    let labels = jev_display_labels(q.descriptions.len());
    let chosen = probabilities
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let mut sorted = probabilities.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let margin = sorted[0] - sorted.get(1).copied().unwrap_or(0.0);
    let entropy = -probabilities
        .iter()
        .filter(|probability| **probability > 0.0)
        .map(|probability| probability * probability.ln())
        .sum::<f32>();
    let score = (q.mode == JevMode::Score).then(|| {
        probabilities
            .iter()
            .zip(&q.values)
            .map(|(probability, value)| probability * value)
            .sum()
    });
    Ok(JevResult {
        mode: q.mode,
        question: q.text.clone(),
        labels: labels.clone(),
        descriptions: q.descriptions.clone(),
        values: q.values.clone(),
        probabilities: probabilities.clone(),
        choice_label: Some(labels[chosen].clone()),
        // Binary mode has two candidates, so it never reaches this path.
        positive_label: q.positive_label,
        probability_positive: None,
        score,
        confidence: probabilities[chosen],
        entropy,
        margin,
        prefill_ms: prefill_ms + final_result.prefill_ms,
        selected: Vec::new(),
    })
}

#[cfg(test)]
mod image_arch_tests {
    use super::image_supported_arch;

    /// The regression: `qwen35moe` (MiniCPM-V 4.7 35B-A3B) was missing here while
    /// the plain multimodal gate already accepted it, so `--jev --image` and
    /// `/v1/jev/image` refused a model that could chat fine. It rides the same
    /// `minicpmv4_7` projector and the same `Qwen35Model`, so it needs no
    /// separate scorer.
    #[test]
    fn qwen35moe_is_scoreable_with_an_image() {
        assert!(
            image_supported_arch("qwen35moe"),
            "MiniCPM-V 4.7 35B-A3B must be JEV-scorable"
        );
        assert!(image_supported_arch("qwen35"));
        assert!(image_supported_arch("edgeinstant"));
    }

    /// Only the multimodal towers are accepted; a text-only model still errors.
    #[test]
    fn non_multimodal_arches_stay_rejected() {
        for arch in ["llama", "qwen2", "mistral3", "gemma4", ""] {
            assert!(
                !image_supported_arch(arch),
                "{arch:?} has no multimodal tower and must stay rejected"
            );
        }
    }
}

#[cfg(test)]
mod cardinality_tests {
    use super::{
        jev_display_labels, mix_group_probabilities, run_jev_decision_core, JevScorer,
        JEV_LABELS_PER_PASS, JEV_MAX_CARDINALITY,
    };
    use crate::core::tensor::{MetaValue, MetaValueType};
    use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
    use std::collections::HashMap;
    use std::time::Duration;

    /// A tokenizer whose vocabulary holds the letters `A..Z` and the digits,
    /// so every label encodes to exactly one token -- which is what the
    /// scorer needs to tell the labels apart.
    fn label_tokenizer() -> BPETokenizer {
        let mut tokens: Vec<String> = (b'A'..=b'Z')
            .map(|letter| (letter as char).to_string())
            .collect();
        tokens.extend((b'0'..=b'9').map(|digit| (digit as char).to_string()));
        let token_type = MetaValue::Array(
            MetaValueType::Uint32,
            tokens.iter().map(|_| MetaValue::Uint32(1)).collect(),
        );
        let metadata: HashMap<String, MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetaValue::Array(
                    MetaValueType::String,
                    tokens
                        .iter()
                        .map(|token| MetaValue::String(token.clone()))
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.token_type".into(), token_type),
            (
                "tokenizer.ggml.merges".into(),
                MetaValue::Array(MetaValueType::String, Vec::new()),
            ),
            (
                "tokenizer.ggml.add_bos_token".into(),
                MetaValue::Bool(false),
            ),
            (
                "tokenizer.ggml.add_eos_token".into(),
                MetaValue::Bool(false),
            ),
        ]);
        BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned())
            .expect("the label tokenizer")
    }

    /// A scorer that hands out synthetic logits: the candidates named in
    /// `preferred` get a high logit, and the rest a logit that falls with
    /// their position -- so every pass has one clear winner.
    struct FakeScorer {
        tokenizer: BPETokenizer,
        preferred: Vec<String>,
        /// The candidates of the prompt it was asked to build.
        current: Vec<String>,
        /// The candidate counts of the prompts it was asked to build, in
        /// order.
        prompts: Vec<usize>,
    }

    impl FakeScorer {
        fn new(preferred: &[&str]) -> Self {
            Self {
                tokenizer: label_tokenizer(),
                preferred: preferred.iter().map(|name| (*name).to_string()).collect(),
                current: Vec::new(),
                prompts: Vec::new(),
            }
        }
    }

    impl JevScorer for FakeScorer {
        fn scorer_label(&self) -> &'static str {
            "fake"
        }

        fn build_prompt(
            &mut self,
            _context: &str,
            q: &super::PreparedQuestion,
        ) -> Result<(Vec<char>, Vec<u32>), String> {
            self.prompts.push(q.descriptions.len());
            self.current = q.descriptions.clone();
            Ok((super::jev_labels(q), Vec::new()))
        }

        fn forward_logits(&mut self, _token_ids: Vec<u32>) -> Result<(Vec<f32>, Duration), String> {
            let mut logits = vec![0.0f32; self.tokenizer.vocab_size()];
            for (index, candidate) in self.current.iter().enumerate() {
                let bonus = if self.preferred.iter().any(|name| name == candidate) {
                    100.0
                } else {
                    0.0
                };
                let label = super::jev_labels(&super::PreparedQuestion {
                    mode: super::JevMode::Choice,
                    text: String::new(),
                    descriptions: self.current.clone(),
                    values: Vec::new(),
                    positive_label: None,
                })[index];
                let ids = self.tokenizer.encode(
                    &label.to_string(),
                    EncodeOptions {
                        add_special: false,
                        parse_special: false,
                    },
                );
                for id in ids {
                    logits[id as usize] = bonus - index as f32;
                }
            }
            Ok((logits, Duration::from_millis(1)))
        }

        fn tokenizer(&self) -> &BPETokenizer {
            &self.tokenizer
        }
    }

    fn question(count: usize) -> super::PreparedQuestion {
        super::PreparedQuestion {
            mode: super::JevMode::Choice,
            text: "which one".into(),
            descriptions: (0..count)
                .map(|index| format!("candidate {index}"))
                .collect(),
            values: vec![0.0; count],
            positive_label: None,
        }
    }

    /// Up to 26 candidates the labels are the letters the model answers
    /// with; above that they are the candidates' positions.
    #[test]
    fn the_display_labels_switch_to_positions_above_the_letters() {
        assert_eq!(jev_display_labels(3), vec!["A", "B", "C"]);
        assert_eq!(
            jev_display_labels(JEV_LABELS_PER_PASS).last().cloned(),
            Some("Z".to_string())
        );
        assert_eq!(
            jev_display_labels(27).first().cloned(),
            Some("1".to_string())
        );
        assert_eq!(
            jev_display_labels(27).last().cloned(),
            Some("27".to_string())
        );
    }

    /// The mixture is the group's probability times the probability inside
    /// the group.
    #[test]
    fn the_mixture_multiplies_the_group_weight_by_the_candidate_probability() {
        let groups = vec![vec![0.5f32, 0.5], vec![0.25, 0.75]];
        let mixed = mix_group_probabilities(&groups, &[0.4, 0.6]);
        let expected = [0.2f32, 0.2, 0.15, 0.45];
        for (got, want) in mixed.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{got} != {want}");
        }
        assert!((mixed.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    /// A question with more candidates than one pass can carry is scored in
    /// groups, and the group winners face each other in a final pass.
    #[test]
    fn a_long_candidate_set_is_scored_in_groups() {
        let count = JEV_LABELS_PER_PASS + 4;
        let mut scorer = FakeScorer::new(&["candidate 27"]);
        let results =
            run_jev_decision_core("context", &[question(count)], true, &mut scorer).unwrap();
        assert_eq!(results.len(), 1);
        // Two groups plus the final pass.
        assert_eq!(scorer.prompts, vec![JEV_LABELS_PER_PASS, 4, 2]);
        let result = &results[0];
        assert_eq!(result.labels.len(), count);
        assert_eq!(result.labels.first().cloned(), Some("1".to_string()));
        // The preferred candidate wins its group and then the final pass.
        assert_eq!(result.choice_label.clone(), Some("28".to_string()));
        assert!((result.probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        // The candidates that lost their group keep a probability, but a
        // small one: the group's weight multiplies them.
        assert!(result.probabilities[27] > result.probabilities[2]);
    }

    /// A question that fits one pass is still one pass, and its labels stay
    /// the letters.
    #[test]
    fn a_short_candidate_set_is_one_pass_with_letter_labels() {
        let mut scorer = FakeScorer::new(&["candidate 1"]);
        let results = run_jev_decision_core("context", &[question(3)], true, &mut scorer).unwrap();
        assert_eq!(scorer.prompts, vec![3]);
        let result = &results[0];
        assert_eq!(result.labels, vec!["A", "B", "C"]);
        assert_eq!(result.choice_label.clone(), Some("B".to_string()));
    }

    /// The candidate limit is the one TypeSafe's JEV uses.
    #[test]
    fn the_candidate_limit_is_the_typesafe_one() {
        assert_eq!(JEV_MAX_CARDINALITY, 255);
        let error = match super::prepare_jev_questions(
            &[crate::app::jev::types::JevQuestionInput {
                text: "which one".into(),
                options: (0..JEV_MAX_CARDINALITY + 1)
                    .map(|index| format!("candidate {index}"))
                    .collect(),
            }],
            None,
        ) {
            Ok(_) => panic!("{JEV_MAX_CARDINALITY} candidates must be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("255"), "{error}");
    }
}
