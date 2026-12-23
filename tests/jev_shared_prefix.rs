//! JEV passes over one context continue from the KV of the pass before them
//! on the Qwen3 trunk, which Hunyuan-dense rides as well. `#[ignore]`d
//! because it needs real weights; run with a list of GGUFs:
//!
//! ```text
//! RMI_JEV_SHARED_KV_MODELS=models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf:models/Hy-MT2-1.8B-GGUF/Hy-MT2-1.8B-Q8_0.gguf \
//!   cargo test --profile release-fast --test jev_shared_prefix -- --ignored --nocapture
//! ```
//!
//! The scores are compared bitwise. A pass that continues from whole chunks
//! of the previous pass's cache runs the same chunks on the same rows as a
//! forward of its whole prompt, so its logits -- and everything the scorer
//! derives from them -- are the same bits as with `RMI_JEV_SHARED_KV=0`.
//!
//! The timing is what shows the cache was really continued from: the equality
//! alone would also hold for a scorer that never shares anything.

use rust_model_inference::app::{run_jev_decision_data, JevQuestionInput, JevResult};
use rust_model_inference::core::loader::GGUFLoader;
use rust_model_inference::core::tensor::TensorSource;
use rust_model_inference::prompt::jinja;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const PARAGRAPH: &str = "The market square was quiet under a low grey sky, and the first drops \
     of rain left dark spots on the cobblestones. The baker looked up from \
     his stall, wiped his hands on his apron, and began to pull the awning \
     down before the wind could take it. A church bell rang somewhere behind \
     the rooftops, and the shopkeepers hurried to move their crates of fruit \
     and flowers under the arcades. By the time the bell finished, the rain \
     was falling steadily and the square had emptied. ";

#[test]
#[ignore = "requires real weights (set RMI_JEV_SHARED_KV_MODELS)"]
fn passes_over_one_context_score_the_same_bits_as_whole_prefills() {
    let models = std::env::var_os("RMI_JEV_SHARED_KV_MODELS")
        .expect("set RMI_JEV_SHARED_KV_MODELS to the GGUF paths to score with");
    let context = PARAGRAPH.repeat(10);
    for path in std::env::split_paths(&models) {
        let path = Path::new(&path);
        assert!(path.exists(), "model file missing: {}", path.display());
        let source: Arc<dyn TensorSource> = Arc::new(GGUFLoader::from_file(path).unwrap());
        let questions = questions();

        // Without sharing first, so that the shared run does not pay for
        // reading the weights the first time.
        let (fresh, fresh_total) = score(&source, &context, &questions, false);
        let (shared, shared_total) = score(&source, &context, &questions, true);

        println!("{}", path.display());
        println!(
            "{:<44} {:>10} {:>10}  {}",
            "question", "fresh ms", "shared ms", "choice"
        );
        for (index, (fresh, shared)) in fresh.iter().zip(&shared).enumerate() {
            println!(
                "{} {:<40} {:>10} {:>10}  {}",
                index + 1,
                fresh.question,
                fresh.prefill_ms,
                shared.prefill_ms,
                fresh.choice_label.as_deref().unwrap_or("?")
            );
        }
        println!("total {fresh_total} ms without sharing, {shared_total} ms with");

        assert_eq!(fresh.len(), questions.len());
        for (index, (fresh, shared)) in fresh.iter().zip(&shared).enumerate() {
            assert_eq!(
                signature(fresh),
                signature(shared),
                "{}: question {}: {:?}",
                path.display(),
                index + 1,
                fresh.question
            );
        }
        // A pass skips the context only behind a pass with the same system
        // prompt: the modes open with different ones, so a change of mode
        // starts the prompt over. The margin is wide because the skipped part
        // is several times the forwarded one.
        for (index, pair) in fresh.windows(2).enumerate() {
            let (before, whole) = (&pair[0], &pair[1]);
            let continued = &shared[index + 1];
            if before.mode != whole.mode {
                continue;
            }
            assert!(
                continued.prefill_ms * 2 < whole.prefill_ms,
                "{}: question {} did not skip the shared context: {} ms with sharing, \
                 {} ms without",
                path.display(),
                index + 2,
                continued.prefill_ms,
                whole.prefill_ms
            );
        }
    }
}

fn questions() -> Vec<JevQuestionInput> {
    let question = |text: &str, options: &[&str]| JevQuestionInput {
        text: text.into(),
        options: options.iter().map(|option| option.to_string()).collect(),
    };
    vec![
        question("Is it raining now?", &["yes", "no"]),
        question("Does the baker need an umbrella?", &["yes", "no"]),
        question(
            "What is the weather like?",
            &["sunny", "cloudy", "stormy", "snowy", "foggy"],
        ),
        // More candidates than one pass carries. They are scored in groups,
        // and every group's prompt starts with the context and the question.
        question(
            "Which stall is still open?",
            &(0..30)
                .map(|index| match index {
                    0 => "the bakery",
                    1 => "the flower shop",
                    _ => "a closed stall",
                })
                .collect::<Vec<_>>(),
        ),
        question(
            "How heavy is the rain?",
            &["light:1", "moderate:2", "heavy:3"],
        ),
    ]
}

fn score(
    source: &Arc<dyn TensorSource>,
    context: &str,
    questions: &[JevQuestionInput],
    shared_kv: bool,
) -> (Vec<JevResult>, u128) {
    if shared_kv {
        std::env::remove_var("RMI_JEV_SHARED_KV");
    } else {
        std::env::set_var("RMI_JEV_SHARED_KV", "0");
    }
    let started = Instant::now();
    let results = run_jev_decision_data(
        source.clone(),
        context,
        questions,
        None,
        4,
        64,
        jinja::Options::default(),
        4096,
    )
    .unwrap();
    (results, started.elapsed().as_millis())
}

/// Everything the scorer derived from the logits, as bits.
fn signature(result: &JevResult) -> (Option<&str>, Vec<u32>, Option<u32>, [u32; 3]) {
    (
        result.choice_label.as_deref(),
        result
            .probabilities
            .iter()
            .map(|probability| probability.to_bits())
            .collect(),
        result.score.map(f32::to_bits),
        [result.confidence, result.entropy, result.margin].map(f32::to_bits),
    )
}
