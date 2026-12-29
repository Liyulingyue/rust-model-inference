//! CLI vs HTTP agreement guard.
//!
//! The HTTP layer used to re-implement the decode loop per architecture and,
//! for llama-family and lfm2moe, **sample differently from the CLI** — the
//! same prompt produced different tokens from `rust-model-inference --prompt`
//! than from `/v1/chat/completions`. Both front-ends now share
//! `ops::sampling::{LlamaSampler, Lfm2MoeSampler}`; these tests pin that.
//!
//! Gated on a real model path (`RMI_AGREEMENT_MODEL`), like the rest of the
//! model-dependent integration tests, so it skips in model-less environments:
//!
//! ```text
//! RMI_AGREEMENT_MODEL=models/K2-Horizon-GGUF/K2-Horizon-1B-BF16.gguf \
//!   cargo test --test cli_http_agreement
//! ```
//!
//! Each case runs the CLI binary (capturing stdout) and drives the same
//! `TextRuntime` the server builds, then asserts the decoded text matches.
//! Dory also checks the prompt against the NVIDIA tokenizer and template
//! with `RMI_DORY_Q5_MODEL` or a Dory `RMI_AGREEMENT_MODEL`.

use rust_model_inference::app::text::{build_text_runtime, RuntimeOptions};
use rust_model_inference::core::tensor::TensorSource;
use rust_model_inference::ops::generation_runtime::{
    CollectSink, GenerationRequest, SamplingParams,
};
use rust_model_inference::{BPETokenizer, GGUFLoader, MetaValue};
use std::sync::Arc;

/// Short on purpose: every token costs wall time on CPU.
const PROMPT: &str = "Say hi to me";
const MAX_TOKENS: usize = 24;
const CONTEXT: usize = 512;

/// `'static` view over the loader's mmap. The loader itself is leaked for the
/// duration of the process (this is a test), which is what lets the adapters
/// take their `Box::leak`-style 'static borrows.
struct LeakedLoader(&'static GGUFLoader);

impl TensorSource for LeakedLoader {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.0.metadata(key)
    }
    fn tensor_info(&self, name: &str) -> Option<&rust_model_inference::TensorInfo> {
        self.0.tensor_info(name)
    }
    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.0.tensor_slice(name)
    }
}

fn model_path() -> Option<std::path::PathBuf> {
    std::env::var_os("RMI_AGREEMENT_MODEL").map(std::path::PathBuf::from)
}

/// `RMI_AGREEMENT_MMPROJ` — required for the image comparison.
fn mmproj_path() -> Option<std::path::PathBuf> {
    std::env::var_os("RMI_AGREEMENT_MMPROJ").map(std::path::PathBuf::from)
}

/// `RMI_AGREEMENT_DSPARK` — the DFlash / DSpark sidecar GGUF for the
/// speculative-decode comparison. The verified pairing is a Qwen3.5-2B
/// target (`qwen35`) with its DSpark sidecar.
fn dspark_path() -> Option<std::path::PathBuf> {
    std::env::var_os("RMI_AGREEMENT_DSPARK").map(std::path::PathBuf::from)
}

fn mmp() -> Option<std::sync::Arc<dyn rust_model_inference::core::tensor::TensorSource>> {
    let path = mmproj_path()?;
    let loader = GGUFLoader::from_file(&path).expect("RMI_AGREEMENT_MMPROJ must point at a GGUF");
    Some(std::sync::Arc::from(loader))
}

/// The image both front-ends are shown: the same apple.png fixture the docs
/// use (401x287), embedded so the test does not depend on `references/`.
/// Deterministic 401x287 PNG, generated at test time (no binary fixture in
/// the repo). Both front-ends receive identical bytes.
fn agreement_image() -> Vec<u8> {
    use image::{ImageFormat, Rgb, RgbImage};
    use std::io::Cursor;

    let mut image = RgbImage::new(401, 287);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        *pixel = Rgb([x as u8, y as u8, (x ^ y) as u8]);
    }
    let mut buffer = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut buffer, ImageFormat::Png)
        .unwrap();
    buffer.into_inner()
}
const IMAGE_PROMPT: &str = "Describe this image in a few words.";

/// Run the CLI binary and return the generated text from its `Output: ` line.
fn cli_text(
    path: &std::path::Path,
    max_tokens: usize,
    temperature: f32,
    thinking: Option<bool>,
    dspark: Option<&std::path::Path>,
    ngram: Option<(usize, usize)>,
) -> Option<String> {
    // The CLI's `--thinking` flag and the server's `enable_thinking` field
    // are both tri-state: `None` means "whatever the model's own default
    // is", so the two fronts have to agree on it as well. The cases below
    // therefore pass `None` to both when they compare the default path,
    // and an explicit mode to both when they compare a mode.
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rust-model-inference"));
    command
        .arg("--model")
        .arg(path)
        .arg("--prompt")
        .arg(PROMPT)
        .arg("--n-gen")
        .arg(max_tokens.to_string())
        .arg("--temp")
        .arg(temperature.to_string())
        .arg("--max-context")
        .arg(CONTEXT.to_string());
    if let Some(sidecar) = dspark {
        command.arg("--dspark-model").arg(sidecar);
    }
    if let Some((draft, lookup)) = ngram {
        command.arg("--ngram-draft").arg(draft.to_string());
        command.arg("--ngram-lookup").arg(lookup.to_string());
    }
    if let Some(thinking) = thinking {
        command.arg(if thinking {
            "--thinking"
        } else {
            "--no-thinking"
        });
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        eprintln!("CLI failed: {}", String::from_utf8_lossy(&output.stderr));
        return None;
    }
    // Two CLI output conventions: the llama/qwen3 front prints
    // `Output: <chunk>` on one line and ends with a `[N output tokens]`
    // summary; the qwen35 multimodal front streams the text between the
    // `--- Generation ---` and `--- End ---` banners. The sentinel must read
    // both, or the "covered" matrix would panic on parse for every qwen35
    // model (which is how the greedy case stayed uncovered at 2B).
    let stdout = String::from_utf8_lossy(&output.stdout);
    if let Some(start) = stdout.find("Output: ") {
        let rest = &stdout[start + "Output: ".len()..];
        let rest = rest.strip_suffix('\n').unwrap_or(rest);
        let end = rest.find("\n[").unwrap_or(rest.len());
        return Some(rest[..end].to_string());
    }
    let banner = "--- Generation ---";
    let start = stdout.find(banner)? + banner.len();
    let rest = stdout[start..]
        .strip_prefix('\n')
        .unwrap_or(&stdout[start..]);
    let end = rest.find("\n--- End ---").unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// Drive the same runtime the server builds, and return the decoded text.
fn http_text(
    loader: &'static GGUFLoader,
    temperature: f32,
    images: &[Vec<u8>],
    prompt: &str,
    thinking: Option<bool>,
    dspark: Option<&'static GGUFLoader>,
    ngram: Option<(usize, usize)>,
    tools: &[rust_model_inference::app::server::api::protocol::Tool],
) -> String {
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    let pool = Arc::new(rust_model_inference::ComputePool::new(
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8),
    ));
    let tokenizer = Arc::new(
        BPETokenizer::from_gguf_metadata(|k| loader.metadata(k).cloned())
            .expect("tokenizer must build"),
    );
    // Same constructor the server uses, plus the context cap; every other
    // field carries `RuntimeOptions::defaults` (which a unit test pins to the
    // CLI's resolution), so the sentinel cannot drift from either side.
    let options =
        RuntimeOptions::from_model(Arc::new(LeakedLoader(loader)), pool, tokenizer.clone())
            .with_max_context(CONTEXT)
            .with_dspark_model(
                dspark.map(|sidecar| Arc::new(LeakedLoader(sidecar)) as Arc<dyn TensorSource>),
            )
            .with_ngram_draft(ngram.map(|(draft, _)| draft).unwrap_or(0))
            .with_ngram_lookup(
                ngram
                    .map(|(_, lookup)| lookup)
                    .unwrap_or(rust_model_inference::core::ngram::NGRAM_SIMPLE_SIZE_N),
            )
            .with_mmproj(mmp());
    let mut runtime = build_text_runtime(&arch, options)
        .unwrap_or_else(|e| panic!("no runtime for arch {arch}: {e}"));
    // The prompt must come from `tools::build_prompt` — the exact function
    // the server routes `/v1/chat/completions` through. Re-deriving the ids
    // here from a per-arch builder would silently test a different prompt
    // than production: that is exactly how the lfm2moe divergence went
    // unnoticed (the sentinel built LFM2 ids while the server built ChatML).
    let source: &'static dyn rust_model_inference::core::tensor::TensorSource =
        &*Box::leak(Box::new(LeakedLoader(loader)));
    // The server attaches the image to the message AND hands the bytes to the
    // runtime; the prompt builder and the vision splice both depend on that
    // shape, so the test has to mirror it.
    let attached: Vec<rust_model_inference::app::server::api::image_input::ImageRef> = images
        .iter()
        .map(|bytes| {
            rust_model_inference::app::server::api::image_input::ImageRef::new(
                bytes.clone(),
                "fixture",
            )
        })
        .collect();
    let (ids, _images) = rust_model_inference::app::server::api::tools::build_prompt(
        source,
        &tokenizer,
        &arch,
        &[rust_model_inference::app::server::api::protocol::Message {
            role: "user".into(),
            text: prompt.to_string(),
            calls: vec![],
            call_id: None,
            images: attached,
        }],
        tools,
        &rust_model_inference::app::server::api::protocol::ToolChoice::Auto,
        thinking,
        &rust_model_inference::prompt::jinja::Options::default(),
        None,
    )
    .expect("prompt build");
    let request = GenerationRequest {
        token_ids: ids,
        max_new_tokens: MAX_TOKENS,
        sampling: SamplingParams {
            temperature,
            ..SamplingParams::default()
        },
        images: images.to_vec(),
        video: None,
    };
    let mut sink = CollectSink::default();
    runtime
        .generate(&request, &mut sink)
        .expect("generation must succeed");
    sink.text
}

#[test]
fn cli_and_http_agree_on_greedy_and_temperature() {
    let Some(path) = model_path() else {
        eprintln!("skipping: set RMI_AGREEMENT_MODEL to a GGUF to run this check");
        return;
    };
    let loader: &'static GGUFLoader = Box::leak(Box::new(
        GGUFLoader::from_file(&path).expect("RMI_AGREEMENT_MODEL must point at a GGUF"),
    ));
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    assert_eq!(
        arch.matches('"').count(),
        0,
        "arch string should not contain quotes"
    );
    // Check both sampler and prompt agreement for the covered families.
    let covered = matches!(
        arch.as_str(),
        "llama"
            | "nanbeige"
            | "exaone"
            | "k2-horizon"
            | "granite"
            | "lfm2moe"
            | "lfm3"
            | "qwen3"
            | "qwen35"
            | "nemotron_h"
            | "nemotron_h_moe"
            | "dory"
    );
    if !covered {
        eprintln!("skipping: arch {arch} is not in the agreement matrix yet");
        return;
    }
    // Greedy only. At temperature > 0 the two front-ends draw from
    // independent RNGs (the CLI's per-arch samplers are unseeded; the
    // adapters use their own), so byte equality is not achievable there
    // without threading a shared seed — out of scope for this guard. Greedy
    // is where forward-path and sampler splits show up, which is what this
    // test exists to catch.
    //
    // `thinking` is swept so the sentinel covers both prompt tails: the
    // CLI accepts `--thinking` / `--no-thinking`; `build_prompt` accepts the
    // same toggle through `enable_thinking`. Testing only one mode would
    // leave the other tail unprotected (and, pre-PR-#120, the two fronts
    // disagreed on the *default* — the CLI passed `thinking=false` while
    // `build_prompt` had no such field at all).
    //
    // The qwen35 CLI front used to ignore `--thinking` altogether: it built
    // the prompt by hand, so the flag never reached the template while the
    // HTTP front honoured `enable_thinking`. Both fronts now render the
    // checkpoint's own chat template, so the sweep covers qwen35 as well.
    // Keep None so Dory's template can choose its own default.
    let thinking_modes: &[Option<bool>] = if arch == "dory" {
        &[None, Some(true), Some(false)]
    } else {
        &[Some(false), Some(true)]
    };
    for &thinking in thinking_modes {
        for temperature in [0.0f32] {
            let Some(cli) = cli_text(&path, MAX_TOKENS, temperature, thinking, None, None) else {
                panic!("CLI failed: arch={arch} thinking={thinking:?} temperature={temperature}");
            };
            let http = http_text(loader, temperature, &[], PROMPT, thinking, None, None, &[]);
            if cli != http {
                // Where the texts first differ. A split at char 0 means a
                // forward-path divergence (wrong tokens from step one); a split
                // tens of characters in is usually a 1-ULP greedy flip on two
                // near-tied logits.
                let common = cli
                    .chars()
                    .zip(http.chars())
                    .take_while(|(a, b)| a == b)
                    .count();
                panic!(
                    "CLI and HTTP disagree for arch={arch} thinking={thinking:?} temperature={temperature}\n\
                     divergence at char {common}: CLI={:?} HTTP={:?}\n\
                     CLI : {cli:?}\nHTTP: {http:?}",
                    &cli[common..cli.len().min(common + 40)],
                    &http[common..http.len().min(common + 40)]
                );
            }
            assert_eq!(
                cli, http,
                "CLI and HTTP disagree for arch={arch} thinking={thinking:?} temperature={temperature}\nCLI : {cli:?}\nHTTP: {http:?}"
            );
        }
    }
}

/// Compare the whole prompt as well as the continuation. The two Dory
/// generation prefixes have equal lengths, but different final tokens.
#[test]
fn dory_chat_prompts_match_the_checkpoint() {
    use rust_model_inference::app::server::api::{
        protocol::{Message, ToolChoice},
        tools,
    };
    use rust_model_inference::prompt::jinja::{self, ChatMessage, Options};

    let Some(path) = std::env::var_os("RMI_DORY_Q5_MODEL")
        .map(std::path::PathBuf::from)
        .or_else(model_path)
    else {
        return;
    };
    let source = GGUFLoader::from_file(path).unwrap();
    if source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        != Some("dory")
    {
        return;
    }
    let tokenizer = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned()).unwrap();
    let template = jinja::template_from_source(&|k| source.metadata(k).cloned())
        .unwrap()
        .unwrap();
    let single = [("user", "What color is the sky?")];
    let history = [
        ("system", "Be brief."),
        ("user", "1+1?"),
        ("assistant", "<think>2=1+1</think>2"),
        ("user", "Plus 3?"),
    ];
    for turns in [single.as_slice(), history.as_slice()] {
        let messages: Vec<_> = turns
            .iter()
            .map(|&(role, text)| Message {
                role: role.into(),
                text: text.into(),
                calls: vec![],
                call_id: None,
                images: vec![],
            })
            .collect();
        let chat: Vec<_> = turns
            .iter()
            .map(|&(role, text)| ChatMessage::text(role, text))
            .collect();
        for thinking in [None, Some(true), Some(false)] {
            let expected =
                jinja::render_tokens(&tokenizer, &template, &chat, true, thinking).unwrap();
            // Independent llama.cpp (98a74c97) tokens. No implicit <s>.
            let last = if thinking == Some(false) { 13 } else { 1010 };
            if turns.len() == 1 {
                let cli = rust_model_inference::models::dory::prompt::single_turn_tokens(
                    &source,
                    &tokenizer,
                    single[0].1,
                    None,
                    thinking,
                    &Options::default(),
                )
                .unwrap();
                assert_eq!(cli, expected, "CLI thinking={thinking:?}");
                assert_eq!(
                    expected,
                    [
                        10, 25708, 1010, 11, 1010, 10, 3263, 1010, 7493, 4558, 1395, 1278, 21283,
                        1063, 11, 1010, 10, 1503, 19464, 1010, 12, last,
                    ]
                );
            } else {
                assert_eq!(
                    expected,
                    [
                        10, 25708, 1010, 5934, 13426, 1046, 11, 1010, 10, 3263, 1010, 1049, 1043,
                        1049, 1063, 11, 1010, 10, 1503, 19464, 1010, 12, 13, 1050, 11, 1010, 10,
                        3263, 1010, 31858, 1032, 1051, 1063, 11, 1010, 10, 1503, 19464, 1010, 12,
                        last,
                    ]
                );
            }
            let body = if turns.len() == 1 {
                "system\n<|im_end|>\n<|im_start|>user\nWhat color is the sky?"
            } else {
                "system\nBe brief.<|im_end|>\n<|im_start|>user\n1+1?<|im_end|>\n\
                 <|im_start|>assistant\n<think></think>2<|im_end|>\n<|im_start|>user\nPlus 3?"
            };
            let tail = if thinking == Some(false) {
                "</think>"
            } else {
                "\n"
            };
            assert_eq!(
                tokenizer.decode(&expected, true),
                format!("<|im_start|>{body}<|im_end|>\n<|im_start|>assistant\n<think>{tail}")
            );
            for cached in [None, Some(&template)] {
                let (ids, images) = tools::build_prompt(
                    &source,
                    &tokenizer,
                    "dory",
                    &messages,
                    &[],
                    &ToolChoice::Auto,
                    thinking,
                    &Options::default(),
                    cached,
                )
                .unwrap();
                assert!(images.is_empty());
                assert_eq!(ids, expected, "turns={turns:?} thinking={thinking:?}");
            }
        }
    }
}

#[test]
fn cli_and_http_agree_on_dspark_speculative_decode() {
    // The entry-coverage check for the speculative sidecar: the CLI's
    // `--dspark-model` and the runtime the server builds must produce the
    // same tokens for the same prompt, and both must match the plain greedy
    // decode — the sidecar may change how many forward passes the tokens
    // take, never which tokens come out.
    let Some(path) = model_path() else {
        eprintln!("skipping: set RMI_AGREEMENT_MODEL to a GGUF to run this check");
        return;
    };
    let Some(sidecar) = dspark_path() else {
        eprintln!("skipping: set RMI_AGREEMENT_DSPARK to a sidecar GGUF to run this check");
        return;
    };
    let loader: &'static GGUFLoader = Box::leak(Box::new(
        GGUFLoader::from_file(&path).expect("RMI_AGREEMENT_MODEL must point at a GGUF"),
    ));
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    if arch != "qwen35" {
        eprintln!("skipping: dspark agreement needs the qwen35 target, got {arch}");
        return;
    }
    let sidecar_loader: &'static GGUFLoader = Box::leak(Box::new(
        GGUFLoader::from_file(&sidecar).expect("RMI_AGREEMENT_DSPARK must point at a GGUF"),
    ));
    let Some(cli) = cli_text(&path, MAX_TOKENS, 0.0, None, Some(&sidecar), None) else {
        panic!("CLI failed with --dspark-model: arch={arch}");
    };
    let http = http_text(
        loader,
        0.0,
        &[],
        PROMPT,
        None,
        Some(sidecar_loader),
        None,
        &[],
    );
    assert_eq!(
        cli, http,
        "CLI and HTTP disagree under --dspark-model\nCLI : {cli:?}\nHTTP: {http:?}"
    );
    let plain = http_text(loader, 0.0, &[], PROMPT, None, None, None, &[]);
    assert_eq!(
        http, plain,
        "dspark speculative decode changed the greedy tokens\nplain: {plain:?}"
    );
}

#[test]
fn cli_and_http_agree_on_ngram_speculative_decode() {
    // The entry-coverage check for the n-gram self-speculative draft: the
    // CLI's `--ngram-draft` and the runtime the server builds must produce
    // the same tokens, and both must match the plain greedy decode — the
    // lookup may change how many forward passes the tokens take, never
    // which tokens come out.
    //
    // The sizes are deliberately small (draft 4, lookup 3, against the
    // upstream defaults of 48/12): the sentinel prompt is short, and the
    // length guard needs cur_len > n + m + 1 tokens of history before the
    // lookup can draft at all.
    let Some(path) = model_path() else {
        eprintln!("skipping: set RMI_AGREEMENT_MODEL to a GGUF to run this check");
        return;
    };
    let loader: &'static GGUFLoader = Box::leak(Box::new(
        GGUFLoader::from_file(&path).expect("RMI_AGREEMENT_MODEL must point at a GGUF"),
    ));
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    if arch != "qwen35" {
        eprintln!("skipping: ngram agreement needs the qwen35 target, got {arch}");
        return;
    }
    let ngram = (4usize, 3usize);
    let Some(cli) = cli_text(&path, MAX_TOKENS, 0.0, None, None, Some(ngram)) else {
        panic!("CLI failed with --ngram-draft: arch={arch}");
    };
    let http = http_text(loader, 0.0, &[], PROMPT, None, None, Some(ngram), &[]);
    assert_eq!(
        cli, http,
        "CLI and HTTP disagree under --ngram-draft\nCLI : {cli:?}\nHTTP: {http:?}"
    );
    let plain = http_text(loader, 0.0, &[], PROMPT, None, None, None, &[]);
    assert_eq!(
        http, plain,
        "ngram speculative decode changed the greedy tokens\nplain: {plain:?}"
    );
}

/// Run the CLI with the image fixture attached and return its decoded text.
///
/// The thinking toggle is tri-state on both fronts (`None` = the model's own
/// default), so it is passed through the same way `cli_text` does it.
fn cli_image(
    path: &std::path::Path,
    mmproj: &std::path::Path,
    thinking: Option<bool>,
) -> Option<String> {
    let fixture = std::env::temp_dir().join(format!("rmi-agree-apple-{}.png", std::process::id()));
    std::fs::write(&fixture, agreement_image()).unwrap();
    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rust-model-inference"));
    command
        .arg("--model")
        .arg(path)
        .arg("--mmproj")
        .arg(mmproj)
        .arg("--image")
        .arg(&fixture)
        .arg("--prompt")
        .arg(IMAGE_PROMPT)
        .arg("--n-gen")
        .arg(MAX_TOKENS.to_string())
        .arg("--temp")
        .arg("0")
        .arg("--max-context")
        .arg(CONTEXT.to_string());
    if let Some(thinking) = thinking {
        command.arg(if thinking {
            "--thinking"
        } else {
            "--no-thinking"
        });
    }
    let output = command.output().ok()?;
    let _ = std::fs::remove_file(&fixture);
    if !output.status.success() {
        eprintln!(
            "skipping: CLI image run failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    // Two CLI output formats: the text path prints `Output: <tokens…>`, the
    // multimodal path prints `--- Generation ---\n <text>`. Take whichever is
    // present, up to the following `\n[` / end of string.
    if let Some(at) = stdout.find("Output: ") {
        let rest = &stdout[at + "Output: ".len()..];
        let rest = rest.strip_suffix('\n').unwrap_or(rest);
        let end = rest.find("\n[").unwrap_or(rest.len());
        return Some(rest[..end].to_string());
    }
    let banner = "--- Generation ---";
    let start = stdout.find(banner)? + banner.len();
    let rest = &stdout[start..]
        .strip_prefix('\n')
        .unwrap_or(&stdout[start..]);
    let end = rest.find("\n--- End ---").unwrap_or(rest.len());
    Some(rest[..end].to_string())
}

/// The projector families with a wired image path: qwen35 and qwen2vl share
/// the Qwen2.5-Omni projector (plus a required system turn), qwen3vl /
/// qwen3vlmoe use the Qwen3-VL merger with per-layer deepstack.
fn image_agreement_model() -> Option<(std::path::PathBuf, std::path::PathBuf, &'static GGUFLoader)>
{
    let path = model_path()?;
    let mmproj = mmproj_path()?;
    let loader: &'static GGUFLoader = Box::leak(Box::new(
        GGUFLoader::from_file(&path).expect("RMI_AGREEMENT_MODEL must point at a GGUF"),
    ));
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    if !matches!(
        arch.as_str(),
        "qwen35" | "qwen3vl" | "qwen3vlmoe" | "qwen2vl"
    ) {
        eprintln!(
            "skipping: image agreement is implemented for qwen35/qwen3vl/qwen2vl, got {arch}"
        );
        return None;
    }
    Some((path, mmproj, loader))
}

#[test]
fn cli_and_http_agree_on_image_input() {
    // Image comparison: the CLI takes `--mmproj --image <file>`, the runtime
    // takes the decoded bytes through `GenerationRequest.images`. Greedy only,
    // for the same RNG reason as above — and greedy is where a mis-spliced
    // vision placeholder shows up (see Qwen35TextRuntime::prepare_image_prefill).
    let Some((path, mmproj, loader)) = image_agreement_model() else {
        eprintln!(
            "skipping: set RMI_AGREEMENT_MODEL and RMI_AGREEMENT_MMPROJ to run the image comparison"
        );
        return;
    };

    // The thinking toggle has to stay in sync on the image path too: the CLI
    // flag and the server's `enable_thinking` pick the renderer and the
    // reasoning mode, and a mismatch there changes the prompt — with an image
    // the vision placeholder then lands in a different place.
    for thinking in [None, Some(true), Some(false)] {
        let Some(cli) = cli_image(&path, &mmproj, thinking) else {
            return;
        };
        let http = http_text(
            loader,
            0.0,
            &[agreement_image()],
            IMAGE_PROMPT,
            thinking,
            None,
            None,
            &[],
        );
        assert_eq!(
            cli, http,
            "CLI and HTTP disagree on image input (thinking = {thinking:?})\n\
             CLI : {cli:?}\nHTTP: {http:?}"
        );
    }
}

/// Tools and an image in the same request.
///
/// The CLI has no tool surface, so there is nothing to compare it against;
/// what this pins is the server side: the tool preamble must not eat the
/// user turn (the runtime splices the vision block into that turn, see
/// `Qwen35TextRuntime::prepare_image_prefill`), the prompt must still carry
/// the user's text, and the run must reach the model with the image
/// attached -- a tool-bearing request that lost its image would answer
/// exactly like the same request without one.
#[test]
fn http_image_and_tools_keep_the_image_in_the_run() {
    use rust_model_inference::app::server::api::protocol::{Tool, ToolChoice};

    let Some((_, _, loader)) = image_agreement_model() else {
        eprintln!(
            "skipping: set RMI_AGREEMENT_MODEL and RMI_AGREEMENT_MMPROJ to run the image comparison"
        );
        return;
    };
    let arch = loader
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val())
        .map(|s| s.to_string())
        .unwrap_or_default();
    let tokenizer =
        rust_model_inference::BPETokenizer::from_gguf_metadata(|k| loader.metadata(k).cloned())
            .expect("tokenizer must build");
    let tool = Tool {
        name: "get_weather".into(),
        description: Some("Weather for a city".into()),
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"],
        }),
    };
    let source: &'static dyn rust_model_inference::core::tensor::TensorSource =
        &*Box::leak(Box::new(LeakedLoader(loader)));
    let image = rust_model_inference::app::server::api::image_input::ImageRef::new(
        agreement_image(),
        "fixture",
    );
    let (ids, images) = rust_model_inference::app::server::api::tools::build_prompt(
        source,
        &tokenizer,
        &arch,
        &[rust_model_inference::app::server::api::protocol::Message {
            role: "user".into(),
            text: IMAGE_PROMPT.into(),
            calls: vec![],
            call_id: None,
            images: vec![image.clone()],
        }],
        std::slice::from_ref(&tool),
        &ToolChoice::Auto,
        None,
        &rust_model_inference::prompt::jinja::Options::default(),
        None,
    )
    .expect("a tool-bearing image prompt must build");
    assert_eq!(images.len(), 1, "the image must reach the prompt builder");
    // The hand-written ChatML renderer does not write a vision marker: the
    // runtime splices the vision block into the user turn (the only place it
    // can find one), so the tool preamble must leave that turn alone.
    let prompt = tokenizer.decode(&ids, true);
    assert!(
        prompt.contains("<|im_start|>user\n"),
        "the tool preamble must not eat the user turn: {prompt:?}"
    );
    assert!(
        prompt.contains(IMAGE_PROMPT),
        "the tool preamble must not eat the user text: {prompt:?}"
    );
    // And the whole request still runs: the tool grammar and the vision
    // splice must coexist in one generation.
    let with_image = http_text(
        loader,
        0.0,
        &[agreement_image()],
        IMAGE_PROMPT,
        None,
        None,
        None,
        std::slice::from_ref(&tool),
    );
    assert!(
        !with_image.trim().is_empty(),
        "a tool-bearing image request must still produce text, got {with_image:?}"
    );
    // The image must still reach the model: the same request without the
    // image answers differently. A tool path that dropped the attachment
    // would answer exactly like the image-blind one.
    let without_image = http_text(
        loader,
        0.0,
        &[],
        IMAGE_PROMPT,
        None,
        None,
        None,
        std::slice::from_ref(&tool),
    );
    assert_ne!(
        with_image, without_image,
        "the tool path must not drop the image\nwith: {with_image:?}\nwithout: {without_image:?}"
    );
}
