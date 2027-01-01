pub mod ace_music;
pub(crate) mod asr;
pub mod audio;
pub mod audio_chat;
pub mod audio_video;
pub mod cli;
pub mod decision;
pub(crate) mod diffusion;
mod duplex;
pub mod element_recognition;
pub mod flung;
pub mod geometry;
pub mod image_upscale;
pub mod image_vectorization;
pub mod iris_video;
pub(crate) mod jev;
pub(crate) mod media;
mod minicpmo;
pub mod ocr_nano;
pub(crate) mod omni;
pub(crate) mod qwen_drive;
pub(crate) mod selftest;
pub mod server;
pub mod system_one;
pub mod text;
pub(crate) mod tts;
pub mod video_generation;
pub mod wevisone_vl;
pub mod world_action;
pub(crate) mod yue2;

pub use crate::models::qwen3::embedding::{
    compute_embedding as qwen3_compute_embedding, run_embedding as qwen3_run_embedding,
};
pub use ace_music::run_ace_music_cli;
pub use asr::run_asr_cli;
pub use cli::{
    ace_music_cli_options, astronex_cli_options, dreamx_cli_options, inference_step_budget,
    init_rayon_global_pool, longcat_cli_options, normalize_tts_language, parse_cli_options,
    per_second, qwen_drive_cli_options, resolve_cli_generation_options, resolve_thread_count,
    transcription_options, validate_cli_options, validate_cli_options_with_sampling,
    validate_qwen3vl_decoder_mode, yue2_cli_options, z_image_cli_options,
    z_image_cli_options_with_sampling, AceMusicCliOptions, AstronexCliOptions, CliOptions,
    DreamXCliOptions, DreamXOptions, DreamXRefinerOptions, EmbeddingOutput, JevBlockInput,
    KvFormat, LatentUpsampleKind, LongCatCliOptions, PlanningMode, QwenDriveCliOptions,
    QwenDriveHead, RefinerDecoderKind, YuE2CliOptions, ZImageCliOptions, DEFAULT_THREAD_CAP,
};
pub use diffusion::{
    read_f32_file, run_astronex_cli, run_auk_cli, run_dreamx_cli, run_ernie_image_cli,
    run_flux3_cli, run_longcat_image_edit, run_mage_flow_cli, run_ming_image_cli, run_pig_image,
    run_pjit_cli, run_qwen_image_2_1, run_qwen_image_2_1_cli, run_sensenova_u1_cli,
    run_tessera_cli, run_z_image_cli, write_output_atomically, write_png_atomically,
    QwenImage21Request,
};
pub use jev::{
    build_grouped_payload, build_grouped_system, build_jev_inputs, gliner2_schema,
    image_supported_arch, jev_payload_json, jev_system_prompt, load_gliner2_source, parse_schema,
    prepare_jev_grouped_questions, prepare_jev_questions, run_clm_decision, run_clm_scoring,
    run_gliner2_decision, run_gliner2_scoring, run_jev_decision, run_jev_decision_data,
    run_jev_grouped_decision, run_jev_grouped_decision_data, run_jev_grouped_image_decision,
    schema_from_label_sets, schema_from_questions, JevGroupInput, JevGroupedQuestionInput,
    JevInputs, JevMode, JevQuestionInput, JevResult, LabelSet,
};
pub use jev::{
    extract_long_document, parse_boundary_schema, run_gliner2_boundary,
    run_gliner2_boundary_extract, BoundaryDecodeOptions, BoundarySchemaOptions,
    LongDocumentOptions,
};
pub use media::{validate_mmproj_capabilities, MediaKind, ProjectorFamily};
pub use omni::run_omni_embedding;
pub use qwen_drive::run_qwen_drive_cli;
pub use selftest::run_self_test;
pub use text::{
    run_inference, run_interactive, run_interactive_qwen35, run_multimodal,
    run_multimodal_with_tts_postproc, run_multimodal_with_video, run_multimodal_with_video_and_mtp,
    run_multimodal_with_video_capture_text, run_qwen35_family_multimodal_logits,
    run_qwen3_family_multimodal, run_qwen3_family_multimodal_logits, run_shared_inference,
};
pub use tts::{run_tts_cli, synthesize_tts_to_wav, try_run_voxcpm2_cli};
pub use yue2::run_yue2_cli;

use crate::core::tensor::TensorSource;
use crate::format::ggufrs::{open_model_source, ComponentRole};
use std::path::Path;
use std::sync::Arc;

/// `general.architecture` of an already-open source.
pub fn arch_of(source: &dyn TensorSource) -> String {
    source
        .metadata("general.architecture")
        .and_then(crate::core::tensor::MetaValue::to_string_val)
        .unwrap_or_default()
        .to_string()
}

fn is_last_token_embedding(source: &dyn TensorSource, arch: &str) -> bool {
    source
        .metadata(&format!("{arch}.pooling_type"))
        .and_then(crate::core::tensor::MetaValue::to_u64)
        == Some(3)
}

/// Embedding entry point dispatched on `general.architecture`.
///
/// Routes explicitly supported embedding architectures; verification coverage
/// is documented per model in `docs/develop/SUPPORTED_MODELS.md`.
/// An unknown arch is an error rather than a silent fallback (per
/// `.agents/skills/adapting-new-models`).
pub fn embeddinggemma_flavor(arch: &str) -> Option<crate::models::embeddinggemma2::TextGgufFlavor> {
    crate::models::embeddinggemma2::TextGgufFlavor::from_arch_name(arch)
}

pub fn compute_embedding(
    source: &dyn TensorSource,
    prompt: &str,
    n_threads_arg: usize,
) -> Result<Vec<f32>, String> {
    if crate::models::bge_vl::is_visual(source) {
        return crate::models::bge_vl::compute_embedding(source, prompt, None, n_threads_arg);
    }
    if crate::models::bitnet::detect_is_bitnet(source) {
        return crate::models::bitnet::compute_embedding(source, prompt, n_threads_arg);
    }
    match arch_of(source).as_str() {
        "gemma-embedding" => {
            crate::models::gemma_embedding::compute_embedding(source, prompt, n_threads_arg)
        }
        // Google single-GGUF `gemma4-embedding` and the llama.cpp-native
        // `gemma-embedding2` split GGUF (WorldSeek) share one embedding tower;
        // the flavor inside `embeddinggemma2` selects the metadata contract.
        arch if embeddinggemma_flavor(arch).is_some() => {
            crate::models::embeddinggemma2::compute_embedding(source, prompt, n_threads_arg)
        }
        // gemma3 arch: BitNet b1.58 270M (file_type=40) hits the
        // detect_is_bitnet gate above; the standard gemma3 270M-it
        // (and future 1B/4B/12B/27B) falls through to the standard
        // path here. Both paths live in `models::gemma3` and share
        // the same SPM tokenizer (`tokenizer.ggml.model = "llama"`,
        // `pre = "default"`, no merges).
        "gemma3" => crate::models::gemma3::compute_embedding(source, prompt, n_threads_arg),
        // gemma2 (standard, non-BitNet). Shares tensor layout with
        // the llama trunk; arch-specific GeGLU + softcap + sliding
        // window is wired inside `models::llama::trunk`.
        "gemma2" if is_last_token_embedding(source, "gemma2") => {
            crate::models::decoder_embedding::compute_embedding(source, prompt, n_threads_arg)
        }
        "gemma2" => crate::models::gemma2::compute_embedding(source, prompt, n_threads_arg),
        "bert" | "jina-bert-v2" | "nomic-bert" | "nomic-bert-moe" => {
            crate::models::bert_family::compute_embedding(source, prompt, n_threads_arg)
        }
        "qwen3" => qwen3_compute_embedding(source, prompt, n_threads_arg),
        "llama" if is_last_token_embedding(source, "llama") => {
            crate::models::decoder_embedding::compute_embedding(source, prompt, n_threads_arg)
        }
        "qwen2" => {
            crate::models::decoder_embedding::compute_embedding(source, prompt, n_threads_arg)
        }
        other => Err(format!("unsupported embedding architecture {other:?}")),
    }
}

/// CLI-facing embedding entry point, same dispatch rule as [`compute_embedding`].
pub fn run_embedding(
    source: &dyn TensorSource,
    prompt: &str,
    n_threads_arg: usize,
    kv_format: KvFormat,
    output: EmbeddingOutput,
) {
    if crate::models::bge_vl::is_visual(source) {
        compute_embedding(source, prompt, n_threads_arg)
            .map(|values| crate::models::bert_family::print_embedding(&values, output))
            .unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(1);
            });
        return;
    }
    let arch = arch_of(source);
    match arch.as_str() {
        arch if embeddinggemma_flavor(arch).is_some() => {
            crate::models::embeddinggemma2::run_embedding(
                source,
                prompt,
                n_threads_arg,
                kv_format,
                output,
            )
        }
        "gemma-embedding" => crate::models::gemma_embedding::run_embedding(
            source,
            prompt,
            n_threads_arg,
            kv_format,
            output,
        ),
        // BitNet b1.58 (file_type=40 + per-projection `*_norm_in`
        // tensors). Architecture-neutral dispatch inside the BitNet
        // trunk family: `bitnet::compute_embedding` reads
        // `general.architecture` and routes to `qwen3_arch` /
        // `gemma3_arch` accordingly. The qwen3 / gemma3 standard
        // trunks below are BitNet-free.
        arch if crate::models::bitnet::detect_is_bitnet(source) => {
            crate::models::bitnet::run_embedding(source, prompt, n_threads_arg, kv_format, output)
        }
        "bert" | "jina-bert-v2" | "nomic-bert" | "nomic-bert-moe" => {
            crate::models::bert_family::run_embedding(
                source,
                prompt,
                n_threads_arg,
                kv_format,
                output,
            )
        }
        "gemma3" => {
            crate::models::gemma3::run_embedding(source, prompt, n_threads_arg, kv_format, output)
        }
        "gemma2" if is_last_token_embedding(source, "gemma2") => {
            crate::models::decoder_embedding::run_embedding(
                source,
                prompt,
                n_threads_arg,
                kv_format,
                output,
            )
        }
        "gemma2" => crate::models::gemma2::compute_embedding(source, prompt, n_threads_arg)
            .map(|embedding| crate::models::bert_family::print_embedding(&embedding, output))
            .unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(1);
            }),
        "llama" if is_last_token_embedding(source, "llama") => {
            crate::models::decoder_embedding::run_embedding(
                source,
                prompt,
                n_threads_arg,
                kv_format,
                output,
            )
        }
        "qwen2" => crate::models::decoder_embedding::run_embedding(
            source,
            prompt,
            n_threads_arg,
            kv_format,
            output,
        ),
        "qwen3" => qwen3_run_embedding(source, prompt, n_threads_arg, kv_format, output),
        other => {
            eprintln!("unsupported embedding architecture {other:?}");
            std::process::exit(1);
        }
    }
}

/// Cross-encoder rerank entry point. Dispatches on architecture:
///
/// - `jina-bert-v2` with `cls.weight` + `cls.bias`: bidirectional BERT
///   forward + CLS-row projection (`src/models/bert_family::compute_rerank_score`).
/// - `qwen3` with `pooling_type = 4` + `cls.output.weight`: causal prefill
///   of the standard ChatML prompt + last-token classification head
///   (`src/models/qwen3::trunk`).
/// - `qwen35` with the Kreflux scalar-reward markers: render the checkpoint's
///   user/assistant chat template, left-truncate to 4096 tokens by default,
///   and project the last normalized hidden state to one raw reward logit.
///
/// Anything else returns an error rather than falling back to a generic
/// embedder — rerank is a deliberately arch-locked contract and silently
/// degrading to embedding would be the wrong failure mode.
pub fn run_rerank(
    source: Arc<dyn TensorSource>,
    query: &str,
    documents: &[String],
    n_threads_arg: usize,
    instruction: Option<&str>,
    max_tokens: Option<usize>,
    prefill_batch_size: usize,
) -> Result<Vec<f32>, String> {
    let arch = arch_of(source.as_ref());
    match arch.as_str() {
        "jina-bert-v2" => crate::models::bert_family::compute_rerank_score(
            source.as_ref(),
            query,
            documents,
            n_threads_arg,
        ),
        "qwen3" => crate::models::qwen3::trunk::score_qwen3_rerank(
            source,
            query,
            documents,
            n_threads_arg,
            instruction,
        ),
        "qwen35" => {
            if instruction.is_some() {
                return Err(
                    "--rerank-instruction is not supported by Kreflux-Reward-9B; \
                     its prompt contract is user/assistant messages only"
                        .into(),
                );
            }
            let pool = Arc::new(crate::core::thread_pool::ComputePool::new(
                n_threads_arg.max(1),
            ));
            let mut model = crate::models::qwen35::Qwen35RewardModel::from_source(
                source.as_ref(),
                pool,
                prefill_batch_size,
            )?;
            model.score_responses(query, documents, max_tokens)
        }
        other => Err(format!(
            "--rerank does not support architecture {other:?}; \
             expected jina-bert-v2 (with cls.weight + cls.bias), qwen3 \
             (with pooling_type=4 + cls.output.weight), or qwen35 \
             (with qwen35.classifier.task=scalar_reward)"
        )),
    }
}

pub fn reject_incomplete_z_image_architecture(arch: &str) -> Result<(), String> {
    if arch == "pig" {
        return Err("Z-Image model requires --text-encoder, --vae, --prompt, and --out".into());
    }
    Ok(())
}

pub fn open_or_exit(path: &Path, role: ComponentRole) -> Box<dyn TensorSource> {
    open_model_source(path, role).unwrap_or_else(|error| {
        eprintln!(
            "Failed to load {} component from {}: {error}",
            match role {
                ComponentRole::Llm => "LLM",
                ComponentRole::Mmproj => "mmproj",
            },
            path.display(),
        );
        std::process::exit(1);
    })
}

/// Unwrap a startup-time value or exit with the usual error prefix, for the
/// call sites inside a `match` that already returned.
pub fn unwrap_or_exit<T>(result: Result<T, String>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => {
            eprintln!("Inference error: {error}");
            std::process::exit(1);
        }
    }
}

pub fn run_or_exit(result: Result<(), String>) {
    if let Err(error) = result {
        eprintln!("Inference error: {error}");
        std::process::exit(1);
    }
}
