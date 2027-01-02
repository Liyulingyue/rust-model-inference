//! MiniCPM-o 4.5 / 5.5 (Qwen3 or Qwen3.5 MoE + separate OpenBMB projectors).
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::BPETokenizer;
use crate::models::minicpmv::slicing::{slice_grid, ImageSize};
use crate::models::qwen3::{qwen_text_positions, Qwen3Model};
use crate::ComputePool;
use std::ops::Range;
use std::sync::Arc;
pub mod audio;
pub(crate) mod conversation;
#[cfg(feature = "vulkan")]
mod device;
pub(crate) mod duplex;
pub(crate) mod prompt;
pub(crate) mod runtime;
pub(crate) mod runtime55;
pub(crate) mod speech;
pub mod video;
mod vision;

const WIDTH: usize = 4096;
const IMAGE: u32 = 151669;
const SLICE: u32 = 151679;
const IMAGE_ID: u32 = 151681;
const IM_START: u32 = 151644;
const NEWLINE: u32 = 198;
const QUERIES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V45,
    V55,
}

pub fn version(s: &dyn TensorSource) -> Option<Version> {
    let arch = s
        .metadata("general.architecture")
        .and_then(|v| v.to_string_val());
    let image = s
        .metadata("tokenizer.ggml.tokens")
        .and_then(|v| v.to_arr())
        .and_then(|tokens| tokens.get(IMAGE as usize))
        .and_then(|m| m.to_string_val());
    if arch == Some("qwen3")
        && s.metadata("qwen3.embedding_length")
            .and_then(|v| v.to_u64())
            == Some(4096)
        && s.metadata("qwen3.block_count").and_then(|v| v.to_u64()) == Some(36)
        && image == Some("<image>")
        && s.tensor_info("token_embd.weight")
            .is_some_and(|t| t.dims == [4096, 151748])
    {
        return Some(Version::V45);
    }
    if arch == Some("qwen35moe")
        && s.metadata("qwen35moe.embedding_length")
            .and_then(|v| v.to_u64())
            == Some(2048)
        && s.metadata("qwen35moe.block_count").and_then(|v| v.to_u64()) == Some(40)
        && s.metadata("tokenizer.ggml.tokens")
            .and_then(|v| v.to_arr())
            .and_then(|tokens| tokens.get(248078))
            .and_then(|m| m.to_string_val())
            == Some("<image>")
        && s.tensor_info("token_embd.weight")
            .is_some_and(|t| t.dims == [2048, 248168])
    {
        return Some(Version::V55);
    }
    None
}

pub fn matches(s: &dyn TensorSource) -> bool {
    version(s).is_some()
}

/// Omni answers can close a text span with <|tts_eos|> before a speech turn.
/// The decoder also stops at ChatML im_end. Do not continue into score reports.
pub fn text_decoder_tokenizer(
    source: &dyn TensorSource,
    t: &BPETokenizer,
) -> Result<BPETokenizer, String> {
    let id = t
        .token_id("<|tts_eos|>")
        .ok_or("MiniCPM-o tokenizer needs <|tts_eos|>")?;
    BPETokenizer::from_gguf_metadata(|key| {
        if key == "tokenizer.ggml.eos_token_id" {
            Some(crate::core::tensor::MetaValue::Uint32(id))
        } else {
            source.metadata(key).cloned()
        }
    })
}

pub fn user_prompt(
    prompt: &str,
    audios: usize,
    images: usize,
    video: bool,
) -> Result<String, String> {
    if video && images != 0 {
        return Err("MiniCPM-o requires either frames or still images".into());
    }
    if prompt.contains("<|audio|>") && audios == 0 {
        return Err("MiniCPM-o audio marker requires audio".into());
    }
    if prompt.contains("<|audio|>") {
        return Ok(prompt.to_string());
    }
    Ok(format!("{prompt}{}", "\n<|audio|>".repeat(audios)))
}

pub fn is_projector(s: &dyn TensorSource) -> bool {
    matches!(
        s.metadata("clip.minicpmv_version").and_then(|m| m.to_u64()),
        Some(100045 | 100046)
    )
}

pub fn validate(
    s: &dyn TensorSource,
    t: &BPETokenizer,
    projector: Option<&dyn TensorSource>,
) -> Result<(), String> {
    let version = version(s).ok_or(
        "MiniCPM-o 4.5 needs the paired Qwen3 tokenizer and language weights, or 5.5 needs qwen35moe",
    )?;
    if version == Version::V55 {
        return validate_v55(s, t, projector);
    }
    if !matches(s)
        || [
            "<image>",
            "</image>",
            "<slice>",
            "</slice>",
            "<image_id>",
            "</image_id>",
            "<|audio_start|>",
            "<|audio|>",
            "<|audio_end|>",
            "<|im_start|>",
        ]
        .iter()
        .zip([
            IMAGE, 151670, 151679, 151680, 151681, 151682, 151697, 151698, 151699, 151644,
        ])
        .any(|(name, id)| t.token_id(name) != Some(id))
    {
        return Err("MiniCPM-o 4.5 needs the paired Qwen3 tokenizer and language weights".into());
    }
    if let Some(v) = projector {
        for (name, dims) in [
            ("resampler.query", [4096, 64]),
            ("resampler.kv.weight", [1152, 4096]),
            ("resampler.proj.weight", [4096, 4096]),
            ("resampler.pos_embed_k", [4096, 4900]),
        ] {
            if !v.tensor_info(name).is_some_and(|t| t.dims == dims) {
                return Err(format!("Invalid MiniCPM-o resampler: {name}"));
            }
        }
        if v.metadata("clip.projector_type")
            .and_then(|m| m.to_string_val())
            != Some("resampler")
        {
            return Err("MiniCPM-o 4.5 requires its vision resampler".into());
        }
        for (key, value) in [
            ("clip.minicpmv_version", 100045),
            ("clip.minicpmv_query_num", 64),
            ("clip.vision.block_count", 27),
            ("clip.vision.patch_size", 14),
            ("clip.vision.embedding_length", 1152),
            ("clip.vision.attention.head_count", 16),
            ("clip.vision.feed_forward_length", 4304),
            ("clip.vision.image_size", 448),
        ] {
            if v.metadata(key).and_then(|m| m.to_u64()) != Some(value) {
                return Err(format!("MiniCPM-o 4.5 requires {key}={value}"));
            }
        }
    }
    Ok(())
}

fn validate_v55(
    s: &dyn TensorSource,
    t: &BPETokenizer,
    projector: Option<&dyn TensorSource>,
) -> Result<(), String> {
    for (name, id) in [
        ("<image>", 248078),
        ("</image>", 248079),
        ("<slice>", 248088),
        ("</slice>", 248089),
        ("<image_id>", 248090),
        ("</image_id>", 248091),
        ("<|audio_start|>", 248070),
        ("<|audio|>", 248096),
        ("<|audio_end|>", 248071),
        ("<|im_start|>", 248045),
        ("<|tts_bos|>", 248100),
        ("<|tts_eos|>", 248101),
        ("<unit>", 248094),
        ("</unit>", 248095),
    ] {
        if t.token_id(name) != Some(id) {
            return Err(format!(
                "MiniCPM-o 5.5 needs the paired tokenizer token {name}={id}"
            ));
        }
    }
    for (key, value) in [
        ("qwen35moe.embedding_length", 2048),
        ("qwen35moe.block_count", 40),
        ("qwen35moe.feed_forward_length", 512),
        ("qwen35moe.attention.head_count", 16),
        ("qwen35moe.attention.head_count_kv", 2),
        ("qwen35moe.attention.key_length", 256),
        ("qwen35moe.attention.value_length", 256),
        ("qwen35moe.expert_count", 256),
        ("qwen35moe.expert_used_count", 8),
        ("qwen35moe.expert_feed_forward_length", 512),
        ("qwen35moe.expert_shared_feed_forward_length", 512),
        ("qwen35moe.ssm.conv_kernel", 4),
        ("qwen35moe.ssm.state_size", 128),
        ("qwen35moe.ssm.group_count", 16),
        ("qwen35moe.ssm.time_step_rank", 32),
        ("qwen35moe.ssm.inner_size", 4096),
        ("qwen35moe.full_attention_interval", 4),
        ("qwen35moe.context_length", 262144),
        ("qwen35moe.rope.dimension_count", 64),
    ] {
        if s.metadata(key).and_then(|v| v.to_u64()) != Some(value) {
            return Err(format!("MiniCPM-o 5.5 requires {key}={value}"));
        }
    }
    for (key, value) in [
        ("qwen35moe.rope.freq_base", 10_000_000.0),
        ("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        if s.metadata(key).and_then(|v| v.to_f64()).map(|v| v as f32) != Some(value) {
            return Err(format!("MiniCPM-o 5.5 requires {key}={value}"));
        }
    }
    let sections = s
        .metadata("qwen35moe.rope.dimension_sections")
        .and_then(|v| v.to_arr())
        .and_then(|values| {
            values
                .iter()
                .map(|value| value.to_u64())
                .collect::<Option<Vec<_>>>()
        });
    if sections.as_deref() != Some(&[11, 11, 10, 0]) {
        return Err("MiniCPM-o 5.5 requires qwen35moe.rope.dimension_sections=[11,11,10,0]".into());
    }
    if !s
        .tensor_info("token_embd.weight")
        .is_some_and(|info| info.dims == [2048, 248168])
        || !s
            .tensor_info("output_norm.weight")
            .is_some_and(|info| info.dims == [2048])
    {
        return Err("MiniCPM-o 5.5 language weights do not match the tokenizer".into());
    }
    if let Some(v) = projector {
        if v.metadata("clip.projector_type")
            .and_then(|m| m.to_string_val())
            != Some("minicpmo5")
        {
            return Err("MiniCPM-o 5.5 requires its minicpmo5 vision projector".into());
        }
        for (key, value) in [
            ("clip.minicpmv_version", 100046),
            ("clip.vision.block_count", 27),
            ("clip.vision.patch_size", 14),
            ("clip.vision.embedding_length", 1152),
            ("clip.vision.attention.head_count", 16),
            ("clip.vision.feed_forward_length", 4304),
            ("clip.vision.image_size", 448),
            ("clip.vision.projector.scale_factor", 4),
        ] {
            if v.metadata(key).and_then(|m| m.to_u64()) != Some(value) {
                return Err(format!("MiniCPM-o 5.5 requires {key}={value}"));
            }
        }
        for (name, dims) in [
            ("mm.up.weight", &[4608u64, 4608][..]),
            ("mm.down.weight", &[4608, 2048]),
            ("mm.input_norm.weight", &[4608]),
            ("mm.input_norm.bias", &[4608]),
            ("v.position_embd.weight", &[1152, 4900]),
        ] {
            if !v.tensor_info(name).is_some_and(|info| info.dims == dims) {
                return Err(format!("Invalid MiniCPM-o 5.5 vision tensor {name}"));
            }
        }
    }
    Ok(())
}

fn append_tiles(ids: &mut Vec<u32>, cols: usize, rows: usize) -> Vec<Range<usize>> {
    let mut ranges = Vec::new();
    for tile in 0..=cols * rows {
        if tile > 1 && (tile - 1).is_multiple_of(cols) {
            ids.push(NEWLINE);
        }
        let start = if tile == 0 { IMAGE } else { SLICE };
        ids.push(start);
        let begin = ids.len();
        ids.extend(std::iter::repeat_n(0, QUERIES));
        ranges.push(begin..ids.len());
        ids.push(start + 1);
    }
    ranges
}

pub struct Prefill {
    pub tokens: Vec<u32>,
    pub embeddings: Vec<f32>,
    pub positions: Vec<[usize; 4]>,
}

impl Prefill {
    pub fn as_input(&self) -> crate::models::qwen3::Qwen3Input<'_> {
        crate::models::qwen3::Qwen3Input {
            token_ids: &self.tokens,
            positions: &self.positions,
            embeddings: Some(&self.embeddings),
            deepstack_embeddings: None,
        }
    }
    pub fn inject_audio(
        &mut self,
        source: &dyn TensorSource,
        pool: &Arc<ComputePool>,
        clips: &[Vec<f32>],
    ) -> Result<(), String> {
        let mut slots = self
            .tokens
            .iter()
            .zip(self.embeddings.chunks_exact_mut(WIDTH))
            .filter_map(|(&id, row)| (id == 151698).then_some(row));
        for clip in clips {
            let features = audio::encode(source, pool, clip)?;
            for row in features.chunks_exact(WIDTH) {
                slots
                    .next()
                    .ok_or("MiniCPM-o missing audio slot")?
                    .copy_from_slice(row);
            }
        }
        if slots.next().is_some() {
            return Err("MiniCPM-o extra audio slots".into());
        }
        Ok(())
    }
}

type TilePlan = (
    crate::models::minicpmv::SliceInstructions,
    Vec<Range<usize>>,
);

pub(super) fn user_offset_for(
    t: &BPETokenizer,
    prompt: &[u32],
    im_start: u32,
) -> Result<usize, String> {
    let mut prefix = vec![im_start];
    prefix.extend(t.encode("user\n", Default::default()));
    let at = prompt
        .windows(prefix.len())
        .rposition(|part| part == prefix)
        .ok_or("MiniCPM-o image requires a user message")?
        + prefix.len();
    Ok(at)
}

fn user_offset(t: &BPETokenizer, prompt: &[u32]) -> Result<usize, String> {
    user_offset_for(t, prompt, IM_START)
}

pub fn verify_images(prompt: &[u32], count: usize) -> Result<(), String> {
    verify_images_for(prompt, count, IMAGE)
}

pub(super) fn verify_images_for(prompt: &[u32], count: usize, image: u32) -> Result<(), String> {
    let markers = prompt.iter().filter(|&&id| id == image).count();
    if markers != count {
        return Err(format!(
            "MiniCPM-o expected {count} image attachments, found {markers} markers"
        ));
    }
    Ok(())
}

fn layout(
    t: &BPETokenizer,
    prompt: &[u32],
    images: &[image::DynamicImage],
    budget: usize,
) -> Result<(Vec<u32>, Vec<TilePlan>), String> {
    // HTTP preserves attachment offsets. CLI and visual JEV supply a plain
    // string and put all attachments at the start of the last user turn.
    let marked = prompt.contains(&IMAGE);
    if marked {
        verify_images(prompt, images.len())?
    }
    let mut at = if marked { 0 } else { user_offset(t, prompt)? };
    if prompt.len() > budget {
        return Err("MiniCPM-o text exceeds context budget".into());
    }
    let mut ids = Vec::new();
    let mut plans = Vec::new();
    for (index, image) in images.iter().enumerate() {
        if marked {
            let next = at
                + prompt[at..]
                    .iter()
                    .position(|&id| id == IMAGE)
                    .ok_or("Missing image marker")?;
            ids.extend_from_slice(&prompt[at..next]);
            at = next + 1;
        } else if index == 0 {
            ids.extend_from_slice(&prompt[..at]);
        }
        let grid = slice_grid(
            ImageSize {
                width: image.width() as usize,
                height: image.height() as usize,
            },
            448,
            14,
            9,
        );
        if grid.overview_size.width == 0
            || grid.overview_size.height == 0
            || grid.overview_size.width > 980
            || grid.overview_size.height > 980
            || grid
                .slices
                .iter()
                .any(|b| b.width > 980 || b.height > 980 || b.width == 0 || b.height == 0)
        {
            return Err("MiniCPM-o image aspect ratio exceeds position grid".into());
        }
        ids.push(IMAGE_ID);
        ids.extend(t.encode(&index.to_string(), Default::default()));
        ids.push(IMAGE_ID + 1);
        let ranges = append_tiles(&mut ids, grid.grid_size.width, grid.grid_size.height);
        ids.push(NEWLINE);
        if ids.len() > budget {
            return Err("MiniCPM-o image tokens exceed the context budget".into());
        }
        plans.push((grid, ranges));
    }
    ids.extend_from_slice(&prompt[at..]);
    if ids.len() > budget {
        return Err(format!(
            "MiniCPM-o expanded prompt requires {} tokens, budget {budget}",
            ids.len()
        ));
    }

    Ok((ids, plans))
}

pub fn prompt_length(
    t: &BPETokenizer,
    prompt: &[u32],
    images: &[image::DynamicImage],
    budget: usize,
) -> Result<usize, String> {
    Ok(layout(t, prompt, images, budget)?.0.len())
}

pub fn prepare(
    model: &Qwen3Model,
    t: &BPETokenizer,
    projector: &dyn TensorSource,
    prompt: &[u32],
    images: &[image::DynamicImage],
    pool: &Arc<ComputePool>,
    budget: usize,
) -> Result<Prefill, String> {
    let (ids, plans) = layout(t, prompt, images, budget)?;
    let mut embeddings = model.embed_tokens(&ids)?;
    for (image, (grid, ranges)) in images.iter().zip(plans) {
        let resize = |size: ImageSize| {
            image
                .resize_exact(
                    size.width as u32,
                    size.height as u32,
                    image::imageops::FilterType::CatmullRom,
                )
                .to_rgb8()
        };
        let refined = grid.has_slices().then(|| resize(grid.refined_size));
        for (i, range) in ranges.into_iter().enumerate() {
            let tile = if i == 0 {
                resize(grid.overview_size)
            } else {
                let b = grid.slices[i - 1];
                image::imageops::crop_imm(
                    refined.as_ref().unwrap(),
                    b.x as u32,
                    b.y as u32,
                    b.width as u32,
                    b.height as u32,
                )
                .to_image()
            };
            let encoded = vision::encode(projector, &tile, pool)?;
            embeddings[range.start * WIDTH..range.end * WIDTH].copy_from_slice(&encoded);
        }
    }
    Ok(Prefill {
        positions: qwen_text_positions(ids.len()),
        tokens: ids,
        embeddings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires the official vision GGUF and 64x4096 llama.cpp output"]
    fn red_tile_oracle() {
        let _scope = speech::tests::compute();
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        let path = std::env::var_os("MINICPMO_VISION").unwrap();
        let source = open_model_source(std::path::Path::new(&path), ComponentRole::Mmproj).unwrap();
        let image = image::RgbImage::from_pixel(448, 448, image::Rgb([255, 0, 0]));
        let actual =
            vision::encode(source.as_ref(), &image, &Arc::new(ComputePool::new(8))).unwrap();
        assert_eq!(actual.len(), 64 * WIDTH);
        compare(&actual, "MINICPMO_RED_F32", 0.05);
    }

    #[test]
    #[ignore = "requires audio GGUF, mono 16 kHz WAV and reference projector output"]
    fn whisper_oracle() {
        let _scope = speech::tests::compute();
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        let path = std::env::var_os("MINICPMO_AUDIO").unwrap();
        let source = open_model_source(std::path::Path::new(&path), ComponentRole::Mmproj).unwrap();
        audio::validate(source.as_ref()).unwrap();
        let wave = std::fs::read(std::env::var_os("MINICPMO_WAV").unwrap()).unwrap();
        let samples = crate::ops::audio::frontend::decode_pcm16_wav(&wave).unwrap();
        let actual =
            audio::encode(source.as_ref(), &Arc::new(ComputePool::new(8)), &samples).unwrap();
        assert_eq!(actual.len(), samples.len().div_ceil(320) / 5 * WIDTH);
        compare(&actual, "MINICPMO_AUDIO_F32", 0.05);
    }

    pub(super) fn compare(actual: &[f32], file: &str, limit: f64) {
        let expected = std::fs::read(std::env::var_os(file).unwrap()).unwrap();
        assert_eq!(expected.len(), actual.len() * 4);
        let mut norm = 0.;
        let mut error = 0.;
        let mut max_abs = 0f64;
        for (&a, b) in actual.iter().zip(expected.chunks_exact(4)) {
            let b = f32::from_le_bytes(b.try_into().unwrap()) as f64;
            let delta = a as f64 - b;
            norm += b * b;
            error += delta * delta;
            max_abs = max_abs.max(delta.abs());
        }
        let relative = (error / norm).sqrt();
        eprintln!("{file} relative_l2={relative} max_abs={max_abs}");
        assert!(relative < limit);
    }
    #[test]
    fn bad_projector_fails_before_inference() {
        struct Empty;
        impl TensorSource for Empty {
            fn metadata(&self, _: &str) -> Option<&crate::MetaValue> {
                None
            }
            fn tensor_info(&self, _: &str) -> Option<&crate::core::tensor::TensorInfo> {
                None
            }
            fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
                None
            }
        }
        assert!(verify_images(&[IMAGE, 5, IMAGE], 2).is_ok());
        assert!(verify_images(&[IMAGE], 0).is_err());
        assert!(!matches(&Empty));
        assert!(!is_projector(&Empty));
        assert!(audio::validate(&Empty).is_err());
    }
    #[test]
    #[ignore = "requires the pinned Q4_K_M language GGUF"]
    fn greedy_against_llama_cpp() {
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        use crate::models::qwen3::{Qwen3GenerateOptions, Qwen3Input};
        use crate::prompt::jinja::{render_tokens, template_from_source, ChatMessage};
        let path = std::env::var_os("MINICPMO_LLM").unwrap();
        let source: Arc<dyn TensorSource> =
            Arc::from(open_model_source(std::path::Path::new(&path), ComponentRole::Llm).unwrap());
        let t = BPETokenizer::from_gguf_metadata(|k| source.metadata(k).cloned()).unwrap();
        validate(source.as_ref(), &t, None).unwrap();
        let probe = t.encode(
            "photo:<image>?",
            crate::core::tokenizer::EncodeOptions {
                add_special: false,
                parse_special: true,
            },
        );
        verify_images(&probe, 1).unwrap();
        let template = template_from_source(&|k| source.metadata(k).cloned())
            .unwrap()
            .unwrap();
        let text = "List the first five prime numbers separated by commas. No other text.";
        let prompt = render_tokens(
            &t,
            &template,
            &[ChatMessage::text("user", text)],
            true,
            Some(false),
        )
        .unwrap();
        // llama-completion --verbose-prompt, with the official non-thinking suffix.
        assert_eq!(
            prompt,
            [
                151644, 872, 198, 852, 279, 1156, 4236, 10250, 5109, 18663, 553, 76602, 13, 2308,
                1008, 1467, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271
            ]
        );
        let decoder = Arc::new(text_decoder_tokenizer(source.as_ref(), &t).unwrap());
        let model =
            Qwen3Model::from_source(source, decoder, Arc::new(ComputePool::new(8))).unwrap();
        let mut session = runtime::session(
            &model,
            512,
            crate::core::scratchpad::KvFormat::F16,
            crate::compute::ComputePolicy::legacy(),
        )
        .unwrap();
        let positions = qwen_text_positions(prompt.len());
        let answer = session
            .generate(
                Qwen3Input {
                    token_ids: &prompt,
                    positions: &positions,
                    embeddings: None,
                    deepstack_embeddings: None,
                },
                Qwen3GenerateOptions {
                    max_new_tokens: 14,
                    temperature: 0.,
                    prefill_batch_size: 64,
                },
            )
            .unwrap();
        eprintln!("greedy={:?}", answer.token_ids);
        assert_eq!(
            answer.token_ids,
            t.encode("2, 3, 5, 7, 11", Default::default())
        );
    }

    #[test]
    fn overview_only_has_no_slice_tags() {
        let mut ids = Vec::new();
        let ranges = append_tiles(&mut ids, 0, 0);
        assert_eq!(ranges, vec![1..65]);
        assert_eq!(ids.len(), 66);
        assert_eq!(ids[0], IMAGE);
        assert_eq!(ids[65], 151670);
    }

    #[test]
    fn media_prompt_rejects_unpaired_inputs() {
        assert!(user_prompt("<|audio|>", 0, 0, false).is_err());
        assert!(user_prompt("Caption", 0, 1, true).is_err());
        assert_eq!(
            user_prompt("Transcribe", 1, 0, false).unwrap(),
            "Transcribe\n<|audio|>"
        );
    }

    #[test]
    fn overview_and_grid() {
        let mut ids = vec![IMAGE_ID, 15, IMAGE_ID + 1];
        let ranges = append_tiles(&mut ids, 2, 2);
        assert_eq!(ranges.len(), 5);
        assert_eq!(&ids[..4], &[151681, 15, 151682, IMAGE]);
        assert_eq!(ids.iter().filter(|&&id| id == 198).count(), 1);
        for range in ranges {
            assert_eq!(range.len(), 64);
            assert_eq!(ids[range.start - 1] + 1, ids[range.end]);
        }
    }
}
