//! EmbeddingGemma-2 family — multimodal encoder (text + vision [+ audio]).
//!
//! Two GGUF contracts share the same forward math:
//! - `arch = "gemma4-embedding"` (Google EmbeddingGemma-2): a single-GGUF
//!   multi-section encoder, converted by
//!   `tools/converter/embeddinggemma2/convert_embeddinggemma2.py` (BF16, custom
//!   tensor names, `gemma4-embedding.*` metadata). Produces 768-dim embeddings
//!   via mean pooling + a learned projection; text/vision/audio in one file.
//! - `arch = "gemma-embedding2"` text + `clip` mmproj (`projector_type =
//!   gemma4v`) (WorldSeek-Embedding-Mini): the llama.cpp-native split GGUF,
//!   quantized (Q3_K/Q4_K), with llama.cpp tensor names and `gemma-embedding2.*`
//!   metadata. Produces 768-dim L2-normalized embeddings; text + vision.
//!
//! End-to-end forward path lives in this module; convert metadata + tensor
//! contract tests live in `tests/embeddinggemma_2.rs`.

pub mod audio;
pub mod text;
pub mod vision;

use crate::app::cli::{EmbeddingOutput, KvFormat};
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::{BPETokenizer, EncodeOptions};
use std::time::Instant;
use std::{path::Path, sync::Arc};

pub use audio::{EmbeddingGemmaAudioConfig, EmbeddingGemmaAudioModel};
pub use text::{EmbeddingGemmaTextConfig, EmbeddingGemmaTextModel, TextGgufFlavor};
pub use vision::{EmbeddingGemmaVisionConfig, EmbeddingGemmaVisionModel};

fn l2_normalize(values: &mut [f32]) {
    let norm = values.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = 1.0 / norm;
        for value in values.iter_mut() {
            *value *= inv;
        }
    }
}

pub fn compute_embedding(
    source: &dyn TensorSource,
    prompt: &str,
    n_threads_arg: usize,
) -> Result<Vec<f32>, String> {
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())
        .map_err(|error| format!("Failed to initialize tokenizer: {error}"))?;
    compute_embedding_with_tokenizer(source, prompt, n_threads_arg, &tokenizer)
}

/// Same as [`compute_embedding`] with a caller-owned tokenizer: the server
/// caches it once at startup instead of rebuilding the vocabulary per request.
pub fn compute_embedding_with_tokenizer(
    source: &dyn TensorSource,
    prompt: &str,
    n_threads_arg: usize,
    tokenizer: &BPETokenizer,
) -> Result<Vec<f32>, String> {
    let token_ids = tokenizer.encode(
        prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    if token_ids.is_empty() {
        return Err("Embedding input produced no tokens".into());
    }
    let model = EmbeddingGemmaTextModel::from_source(source, n_threads_arg)?;
    let mut embedding = model.forward(&token_ids)?;
    // The llama.cpp `gemma-embedding2` contract (WorldSeek) outputs
    // L2-normalized vectors (llama-server's `/v1/embeddings` default and the
    // model card both normalize); the Google single-GGUF path returns the raw
    // mean-pooled projection.
    if model.config.flavor == text::TextGgufFlavor::LlamaCpp {
        l2_normalize(&mut embedding);
    }
    Ok(embedding)
}

/// Validate the media kinds an EmbeddingGemma-2 flavor supports.
///
/// - `gemma4-embedding` (Google single GGUF): exactly one image or audio,
///   no video.
/// - `gemma-embedding2` (llama.cpp split, WorldSeek): exactly one image,
///   no audio or video.
pub fn validate_media_kinds(
    flavor: TextGgufFlavor,
    has_image: bool,
    has_audio: bool,
    has_video: bool,
) -> Result<(), String> {
    if has_video {
        return Err(match flavor {
            TextGgufFlavor::Google => "EmbeddingGemma video embedding is not implemented".into(),
            TextGgufFlavor::LlamaCpp => {
                "This embedding model accepts an image, not audio or video".into()
            }
        });
    }
    match flavor {
        TextGgufFlavor::Google => {
            if usize::from(has_image) + usize::from(has_audio) != 1 {
                Err("EmbeddingGemma requires exactly one image or audio input".into())
            } else {
                Ok(())
            }
        }
        TextGgufFlavor::LlamaCpp => {
            if has_audio {
                Err("This embedding model accepts an image, not audio or video".into())
            } else if !has_image {
                Err("Image embedding requires an image input".into())
            } else {
                Ok(())
            }
        }
    }
}

/// Encode a single image or audio file, optionally followed by text. All
/// components live in the same GGUF; an external mmproj is unnecessary.
pub fn compute_media_embedding(
    source: Arc<dyn TensorSource>,
    image: Option<&Path>,
    audio: Option<&Path>,
    prompt: &str,
    n_threads: usize,
) -> Result<Vec<f32>, String> {
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())?;
    compute_media_embedding_with_tokenizer(source, image, audio, prompt, n_threads, &tokenizer)
}

/// Same as [`compute_media_embedding`] with a caller-owned tokenizer.
pub fn compute_media_embedding_with_tokenizer(
    source: Arc<dyn TensorSource>,
    image: Option<&Path>,
    audio: Option<&Path>,
    prompt: &str,
    n_threads: usize,
    tokenizer: &BPETokenizer,
) -> Result<Vec<f32>, String> {
    validate_media_kinds(
        TextGgufFlavor::Google,
        image.is_some(),
        audio.is_some(),
        false,
    )?;
    let (kind, soft_tokens) = if let Some(path) = image {
        let model = EmbeddingGemmaVisionModel::from_source(&source, n_threads)?;
        let rgb = crate::app::media::decode_image(path)?.to_rgb8();
        let (width, height) = image_size(
            rgb.width() as usize,
            rgb.height() as usize,
            model.config.patch_size,
            model.config.spatial_merge_size,
            model.config.default_output_length,
        )?;
        let resized = crate::models::gemma4::vision::resize_bicubic_pillow(
            rgb.as_raw(),
            rgb.width() as usize,
            rgb.height() as usize,
            width,
            height,
        )?;
        let pixels: Vec<f32> = resized.iter().map(|&v| v as f32 / 255.0).collect();
        ("image", model.encode(&pixels, height, width)?)
    } else {
        let samples = crate::app::media::decode_audio(audio.unwrap())?;
        let pcm: Vec<i16> = samples
            .iter()
            .map(|&v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16)
            .collect();
        (
            "audio",
            EmbeddingGemmaAudioModel::from_source(&source, n_threads)?.encode(&pcm)?,
        )
    };
    let get_id = |key: &str| -> Result<u32, String> {
        source
            .metadata(key)
            .and_then(|v| v.to_u64())
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("Missing token ID: {key}"))
    };
    let media_id = get_id(&format!("gemma4-embedding.{kind}_token_id"))?;
    let (start, end) = if kind == "image" {
        ("boi", "eoi")
    } else {
        ("boa", "eoa")
    };
    let start_id = get_id(&format!("gemma4-embedding.{start}_token_id"))?;
    let end_id = get_id(&format!("gemma4-embedding.{end}_token_id"))?;
    let model = EmbeddingGemmaTextModel::from_source(source.as_ref(), n_threads)?;
    let rows = soft_tokens.len() / model.config.n_embd;
    let mut tokens = tokenizer.encode(
        prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    if tokens.contains(&media_id) {
        return Err(
            "media placeholders are inserted automatically; omit them from --prompt".into(),
        );
    }
    let bos = get_id("tokenizer.ggml.bos_token_id")?;
    let offset = usize::from(tokens.first() == Some(&bos));
    tokens.splice(
        offset..offset,
        std::iter::once(start_id)
            .chain(std::iter::repeat_n(media_id, rows))
            .chain(std::iter::once(end_id)),
    );
    model.forward_with_soft_tokens(&tokens, media_id, &soft_tokens)
}

// HF Gemma4ImageProcessor's aspect-ratio preserving patch budget.
fn image_size(
    width: usize,
    height: usize,
    patch: usize,
    merge: usize,
    budget: usize,
) -> Result<(usize, usize), String> {
    if [width, height, patch, merge, budget].contains(&0) {
        return Err("invalid EmbeddingGemma image dimensions or patch budget".into());
    }
    let align = patch * merge;
    let factor = ((budget as f64 * (align as f64).powi(2)) / (width as f64 * height as f64)).sqrt();
    let mut w = (width as f64 * factor / align as f64).floor() as usize * align;
    let mut h = (height as f64 * factor / align as f64).floor() as usize * align;
    if h == 0 {
        h = align;
        w = (width / height).min(budget) * align;
    } else if w == 0 {
        w = align;
        h = (height / width).min(budget) * align;
    }
    Ok((w, h))
}

/// The llama.cpp `clip` (`gemma4v`) soft-token limits, matching
/// `tools/mtmd/mtmd-model.cpp`: 70 min / 280 max soft tokens, each covering a
/// `patch * merge` square.
const CLIP_MIN_SOFT_TOKENS: usize = 70;
const CLIP_MAX_SOFT_TOKENS: usize = 280;

/// Validate a llama.cpp `clip` mmproj before a server accepts image requests.
/// This checks the component identity and the metadata the gemma4v tower
/// needs; tensor loading remains request-scoped.
pub fn validate_clip_mmproj(source: &dyn TensorSource) -> Result<(), String> {
    EmbeddingGemmaVisionConfig::from_clip_metadata(source, CLIP_MAX_SOFT_TOKENS).map(|_| ())
}

/// Aspect-ratio preserving resize grid for a llama.cpp `clip` mmproj
/// (`gemma4v` projector). This mirrors mtmd's `calc_size_preserved_ratio`:
/// round each side to the `patch * merge` alignment first, then scale down
/// only if the area exceeds the max-pixel budget and up only if it falls
/// below the min-pixel budget. It intentionally differs from the HF
/// `image_size()` above, which always scales the whole image into the budget.
fn clip_image_size(
    width: usize,
    height: usize,
    patch: usize,
    merge: usize,
) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 || patch == 0 || merge == 0 {
        return Err("invalid clip image dimensions".into());
    }
    let align = patch * merge;
    let max_pixels = CLIP_MAX_SOFT_TOKENS * align * align;
    let min_pixels = CLIP_MIN_SOFT_TOKENS * align * align;
    let round_align = |x: f64| (x / align as f64).round() as usize * align;
    let mut w = round_align(width as f64).max(align);
    let mut h = round_align(height as f64).max(align);
    if w * h > max_pixels {
        let beta = ((width * height) as f64 / max_pixels as f64).sqrt();
        h = ((height as f64 / beta) / align as f64).floor() as usize * align;
        w = ((width as f64 / beta) / align as f64).floor() as usize * align;
        w = w.max(align);
        h = h.max(align);
        // limit_long_edge: a very thin image can still exceed the budget after
        // the floor; cut the long edge back to the budget.
        if w * h > max_pixels {
            if w >= h {
                w = (max_pixels / h / align) as usize * align;
                w = w.max(align);
            }
            if w * h > max_pixels {
                h = (max_pixels / w / align) as usize * align;
                h = h.max(align);
            }
        }
    } else if w * h < min_pixels {
        let beta = (min_pixels as f64 / (width * height) as f64).sqrt();
        h = ((height as f64 * beta) / align as f64).ceil() as usize * align;
        w = ((width as f64 * beta) / align as f64).ceil() as usize * align;
        w = w.max(align);
        h = h.max(align);
    }
    Ok((w, h))
}

/// Encode an image (optionally with a text prompt) for the llama.cpp
/// `gemma-embedding2` text GGUF + a separate `clip` mmproj
/// (`projector_type = gemma4v`). Returns the 768-dim L2-normalized embedding.
pub fn compute_media_embedding_mmproj(
    source: Arc<dyn TensorSource>,
    mmproj: Arc<dyn TensorSource>,
    image: Option<&Path>,
    prompt: &str,
    n_threads: usize,
) -> Result<Vec<f32>, String> {
    let tokenizer = BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned())?;
    compute_media_embedding_mmproj_with_tokenizer(
        source, mmproj, image, prompt, n_threads, &tokenizer,
    )
}

/// Same as [`compute_media_embedding_mmproj`] with a caller-owned tokenizer.
pub fn compute_media_embedding_mmproj_with_tokenizer(
    source: Arc<dyn TensorSource>,
    mmproj: Arc<dyn TensorSource>,
    image: Option<&Path>,
    prompt: &str,
    n_threads: usize,
    tokenizer: &BPETokenizer,
) -> Result<Vec<f32>, String> {
    validate_media_kinds(TextGgufFlavor::LlamaCpp, image.is_some(), false, false)?;
    let path = image.ok_or("Image embedding requires an image input")?;
    let vision =
        EmbeddingGemmaVisionModel::from_clip_source(&mmproj, n_threads, CLIP_MAX_SOFT_TOKENS)?;
    let rgb = crate::app::media::decode_image(path)?.to_rgb8();
    let (width, height) = clip_image_size(
        rgb.width() as usize,
        rgb.height() as usize,
        vision.config.patch_size,
        vision.config.spatial_merge_size,
    )?;
    let resized = crate::models::gemma4::vision::resize_bicubic_pillow(
        rgb.as_raw(),
        rgb.width() as usize,
        rgb.height() as usize,
        width,
        height,
    )?;
    let pixels: Vec<f32> = resized.iter().map(|&v| v as f32 / 255.0).collect();
    let soft_tokens = vision.encode(&pixels, height, width)?;

    let get_literal = |literal: &str, what: &str| -> Result<u32, String> {
        tokenizer
            .token_id(literal)
            .ok_or_else(|| format!("Tokenizer has no {what} token {literal:?}"))
    };
    let boi = get_literal("<|image>", "begin-of-image")?;
    let eoi = get_literal("<image|>", "end-of-image")?;
    let media_id = get_literal("<|image|>", "image placeholder")?;
    let bos = tokenizer.bos_id().ok_or("Tokenizer has no BOS token")?;

    let mut tokens = tokenizer.encode(
        prompt,
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    if tokens.contains(&media_id) {
        return Err(
            "media placeholders are inserted automatically; omit them from --prompt".into(),
        );
    }
    let model = EmbeddingGemmaTextModel::from_source(source.as_ref(), n_threads)?;
    let rows = soft_tokens.len() / model.config.n_embd;
    let offset = usize::from(tokens.first() == Some(&bos));
    tokens.splice(
        offset..offset,
        std::iter::once(boi)
            .chain(std::iter::repeat_n(media_id, rows))
            .chain(std::iter::once(eoi)),
    );
    let mut embedding = model.forward_with_soft_tokens(&tokens, media_id, &soft_tokens)?;
    l2_normalize(&mut embedding);
    Ok(embedding)
}

#[cfg(test)]
mod tests {
    use super::image_size;
    #[test]
    fn image_resize_matches_hf_patch_budget() {
        assert_eq!(image_size(100, 100, 16, 3, 280).unwrap(), (768, 768));
        assert_eq!(image_size(640, 480, 16, 3, 280).unwrap(), (912, 672));
        assert_eq!(image_size(100000, 1, 16, 3, 280).unwrap(), (13440, 48));
        assert!(image_size(0, 1, 16, 3, 280).is_err());
    }
}

pub fn run_embedding(
    source: &dyn TensorSource,
    prompt: &str,
    n_threads_arg: usize,
    _kv_format: KvFormat,
    output: EmbeddingOutput,
) {
    let started = Instant::now();
    let embedding = match compute_embedding(source, prompt, n_threads_arg) {
        Ok(value) => value,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    match output {
        EmbeddingOutput::Summary => {
            println!(
                "Embedding ({} dims, {}ms):",
                embedding.len(),
                started.elapsed().as_millis()
            );
            for value in embedding.iter().take(8) {
                print!("{value:.9} ");
            }
            if embedding.len() > 8 {
                print!("... ");
                for value in &embedding[embedding.len() - 4..] {
                    print!("{value:.9} ");
                }
            }
            println!();
        }
        EmbeddingOutput::Raw => {
            print!("embedding_raw:");
            for value in embedding {
                print!(" {value:.9}");
            }
            println!();
        }
    }
}
