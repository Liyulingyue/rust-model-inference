//! CLI orchestration for the element recognition and label-scoring surfaces.

use super::jev::{self, single, JevInputs, JevQuestionInput, JevResult};
use super::CliOptions;
use crate::core::tensor::TensorSource;
use crate::models::paddleocr_vl::{self, Error, Model, DEFAULT_MAX_TOKENS, MAX_IMAGE_BYTES};
use crate::ops::generation_runtime::CollectSink;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

pub(crate) fn validate_options(options: &CliOptions) -> Result<(), String> {
    if let Some(flag) = &options.invalid_budget_flag {
        return Err(format!("{flag} requires a positive integer"));
    }
    for flag in &options.supplied_flags {
        let allowed = match flag.as_str() {
            "--model" | "--serve" | "--threads" | "--compute" | "--gpu" | "--max-context"
            | "--kv-cache" => true,
            "--image" => !options.serve,
            "--prompt" | "--out" | "--overwrite" | "--temp" | "--temperature" | "--max-tokens"
            | "--n-gen" => !options.serve && !options.jev,
            "--jev" | "--jev-context" | "--jev-question" | "--jev-option" | "--jev-positive"
            | "--jev-output" => !options.serve && options.jev,
            _ => false,
        };
        if !allowed {
            return Err(format!("PaddleOCR-VL does not support {flag} in this mode"));
        }
        if (flag == "--temp" && options.temperature.is_none())
            || (flag == "--prompt" && options.prompt.is_none())
            || (flag == "--image" && options.image.is_none())
        {
            return Err(format!("Missing value for {flag}"));
        }
    }
    if options.temperature.is_some_and(|t| t != 0.0) {
        return Err("PaddleOCR-VL requires greedy decoding (--temp 0)".into());
    }
    if options
        .supplied_flags
        .iter()
        .any(|flag| flag == "--kv-cache")
        && (!options.kv_format_explicit || options.kv_format != super::KvFormat::F32)
    {
        return Err("PaddleOCR-VL uses F32 KV (--kv-cache f32)".into());
    }
    if options.overwrite && options.out.is_none() {
        return Err("--overwrite requires --out".into());
    }
    if !options.serve && !options.jev && options.image.is_none() {
        return Err("PaddleOCR-VL requires --image <path|->".into());
    }
    options.validate_compute_flags()?;
    options.compute_policy().check_build()
}

pub(crate) fn load(
    options: &CliOptions,
    source: Option<Box<dyn TensorSource>>,
) -> Result<Model, String> {
    let available = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let threads = super::resolve_thread_count(options.threads, available);
    let context = options.effective_max_context();
    let policy = options.compute_policy();
    if let Some(source) = source {
        Model::from_gguf(source, threads, context, policy)
    } else {
        Model::load(&options.model, threads, context, policy)
    }
}

pub fn run_cli(options: &CliOptions, source: Option<Box<dyn TensorSource>>) -> Result<(), String> {
    validate_options(options)?;
    let jev = match jev::build_jev_inputs(options)? {
        Some(JevInputs::Single {
            context,
            questions,
            positive,
        }) => {
            let plan = ScorePlan::new(&questions, positive.as_deref())?;
            Some((context, plan))
        }
        Some(JevInputs::Grouped { .. }) => {
            return Err("PaddleOCR-VL supports single-question JEV modes".into())
        }
        None => None,
    };
    let image = options.image.as_deref().map(read_image).transpose()?;
    let model = load(options, source)?;
    if let Some((context, plan)) = jev {
        let results = plan
            .run(&model, image.as_ref(), &context)
            .map_err(|err| err.to_string())?;
        for result in results {
            if options.jev_output_json {
                println!(
                    "{}",
                    serde_json::to_string(&result).map_err(|e| e.to_string())?
                );
            } else {
                println!("{}", result.question);
                if let Some(score) = result.score {
                    println!("score: {score:.4}");
                } else if let Some(choice) = result.choice_label {
                    println!("choice: {choice}");
                }
                for (label, probability) in result.labels.iter().zip(&result.probabilities) {
                    println!("  P({label}): {probability:.4}");
                }
            }
        }
        return Ok(());
    }
    let image = image.ok_or("PaddleOCR-VL requires an image")?;
    let instruction = options
        .prompt
        .as_deref()
        .unwrap_or(paddleocr_vl::Task::Ocr.prompt());
    let result = model
        .recognize(
            &image,
            instruction,
            options.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
            &mut CollectSink::default(),
        )
        .map_err(|err| err.to_string())?;
    if let Some(path) = options.out.as_ref() {
        super::write_output_atomically(path, result.text.as_bytes(), options.overwrite)?;
    } else {
        writeln!(std::io::stdout().lock(), "{}", result.text).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_image(path: &Path) -> Result<image::RgbImage, String> {
    let mut bytes = Vec::new();
    let limit = MAX_IMAGE_BYTES as u64 + 1;
    if path == Path::new("-") {
        std::io::stdin().lock().take(limit).read_to_end(&mut bytes)
    } else {
        std::fs::File::open(path).and_then(|file| file.take(limit).read_to_end(&mut bytes))
    }
    .map_err(|e| format!("Read image {}: {e}", path.display()))?;
    paddleocr_vl::decode_image(&bytes)
}

/// Shared JEV request validation, payload formatting and result readout.
pub(crate) struct ScorePlan(Vec<single::PreparedQuestion>);

impl ScorePlan {
    pub fn new(questions: &[JevQuestionInput], positive: Option<&str>) -> Result<Self, String> {
        if questions.len() > 32 {
            return Err("PaddleOCR-VL JEV accepts at most 32 questions per request".into());
        }
        if positive.is_some_and(|x| !matches!(x, "A" | "B" | "a" | "b")) {
            return Err("PaddleOCR-VL JEV positive label must be A or B".into());
        }
        let plan = jev::prepare_jev_questions(questions, positive)?;
        for question in &plan {
            if question.descriptions.len() > single::JEV_LABELS_PER_PASS {
                return Err("PaddleOCR-VL JEV accepts at most 26 candidates per question".into());
            }
            if question.values.iter().any(|v| !v.is_finite()) {
                return Err("PaddleOCR-VL JEV score values must be finite".into());
            }
            if positive.is_some() && question.mode != jev::JevMode::Binary {
                return Err(
                    "PaddleOCR-VL JEV positive label requires two unweighted options".into(),
                );
            }
        }
        Ok(Self(plan))
    }

    pub fn run(
        &self,
        model: &Model,
        image: Option<&image::RgbImage>,
        context: &str,
    ) -> Result<Vec<JevResult>, Error> {
        self.0
            .iter()
            .map(|question| {
                let labels = single::jev_labels(question);
                let user = jev::jev_payload_json(context, question).map_err(Error::Invalid)?;
                let start = Instant::now();
                let logits = model.score_labels(
                    image,
                    &user,
                    jev::jev_system_prompt(question.mode),
                    &labels,
                )?;
                let (result, _) = single::compute_jev_result_from_labels(
                    question,
                    &labels,
                    &logits,
                    start.elapsed().as_millis(),
                );
                Ok(result)
            })
            .collect()
    }
}
