use crate::core::{tensor::TensorSource, thread_pool::ComputePool, tokenizer::BPETokenizer};
use crate::models::qwen3::{
    vision::{
        media::{build_qwen3_media_positions, inject_qwen_media_embeddings},
        qwen_smart_resize, VisionEncoder, VisionScratchpad,
    },
    Qwen3Model,
};
use crate::ops::generation_runtime::VideoInput;
use crate::prompt::jinja::expand_vision_placeholders;
use image::{DynamicImage, RgbImage};
use std::sync::Arc;

const VIDEO_PAD: &str = "<|video_pad|>";
const VIDEO_SLOT: &str = "<|vision_start|><|video_pad|><|vision_end|>";
const IMAGE_PAD: &str = "<|image_pad|>";
const IMAGE_SLOT: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const MERGED_PATCH: usize = 32;

/// Transformers 4.57.6 Qwen3VLVideoProcessor with the release's pixel budgets.
pub(crate) fn sample_frames(total: usize, fps: f64) -> Result<Vec<usize>, String> {
    if total < 2 || !fps.is_finite() || fps <= 0.0 {
        return Err("Sophon video requires at least two frames and a positive frame rate".into());
    }
    let count = ((total as f64 / fps * 2.0) as usize)
        .clamp(4, 768)
        .min(total);
    let step = (total - 1) as f64 / (count - 1) as f64;
    let mut indices: Vec<_> = (0..count - 1)
        .map(|i| (step * i as f64).round_ties_even() as usize)
        .collect();
    indices.push(total - 1);
    Ok(indices)
}

pub(crate) fn resized_dimensions(
    width: usize,
    height: usize,
    frames: usize,
) -> Result<(usize, usize), String> {
    const MIN_PIXELS: f64 = 4096.0;
    const MAX_PIXELS: f64 = 25_165_824.0;
    if width.min(height) < MERGED_PATCH
        || width.max(height) as f64 / width.min(height) as f64 > 200.0
    {
        return Err(
            "Sophon video dimensions must be at least 32 pixels with an aspect ratio at most 200"
                .into(),
        );
    }
    let factor = MERGED_PATCH as f64;
    let round = |size| (size as f64 / factor).round_ties_even() * factor;
    let w = round(width);
    let h = round(height);
    let temporal = (frames as f64 / 2.0).round_ties_even() * 2.0;
    let volume = frames as f64 * width as f64 * height as f64;
    let (w, h) = if temporal * w * h > MAX_PIXELS {
        let scale = (volume / MAX_PIXELS).sqrt() * factor;
        let down = |size| ((size as f64 / scale).floor() * factor).max(factor);
        (down(width), down(height))
    } else if temporal * w * h < MIN_PIXELS {
        let scale = (MIN_PIXELS / volume).sqrt() / factor;
        let up = |size| (size as f64 * scale).ceil() * factor;
        (up(width), up(height))
    } else {
        (w, h)
    };
    Ok((w as usize, h as usize))
}

pub(crate) fn patch_timestamps(indices: &[usize], fps: f64) -> Vec<f64> {
    indices
        .chunks(2)
        .map(|p| (p[0] as f64 / fps + p[p.len() - 1] as f64 / fps) / 2.0)
        .collect()
}

pub(crate) fn prompt_text(user: &str, images: usize, video: &VideoInput) -> Result<String, String> {
    let count = user.matches(VIDEO_PAD).count();
    if count > 1 {
        return Err("Video placeholder count does not match the attached video".into());
    }
    let mut prefix = String::new();
    let image_slots = user.matches(IMAGE_PAD).count();
    if image_slots != 0 && image_slots != images {
        return Err("Image placeholder count does not match attached images".into());
    }
    if image_slots == 0 {
        prefix.push_str(&IMAGE_SLOT.repeat(images));
    }
    let spans: String = video
        .timestamps
        .iter()
        .map(|t| format!("<{t:.1} seconds>{VIDEO_SLOT}"))
        .collect();
    if count == 0 {
        prefix.push_str(&spans);
        prefix.push_str(user);
    } else {
        prefix.push_str(&user.replacen(
            if user.contains(VIDEO_SLOT) {
                VIDEO_SLOT
            } else {
                VIDEO_PAD
            },
            &spans,
            1,
        ));
    }
    Ok(prefix)
}

fn grid(video: &VideoInput) -> (usize, usize) {
    let frame = &video.frames[0];
    (
        frame.height() as usize / MERGED_PATCH,
        frame.width() as usize / MERGED_PATCH,
    )
}

pub(crate) fn expand_ids(
    tokenizer: &BPETokenizer,
    ids: &[u32],
    video: &VideoInput,
) -> Result<Vec<u32>, String> {
    let pad = tokenizer
        .special_token_id("video_pad")
        .ok_or("Sophon tokenizer has no video token")?;
    let (height, width) = grid(video);
    expand_vision_placeholders(ids, pad, &vec![height * width; video.timestamps.len()])
        .map_err(|e| format!("Sophon video placeholder mismatch: {e}"))
}

pub(crate) struct Prefill {
    pub ids: Vec<u32>,
    pub embeddings: Vec<f32>,
    pub deepstack: Vec<f32>,
    pub positions: Vec<[usize; 4]>,
}

pub(crate) fn prepare(
    model: &Qwen3Model,
    source: &dyn TensorSource,
    pool: Arc<ComputePool>,
    ids: &[u32],
    images: &[DynamicImage],
    video: &VideoInput,
) -> Result<Prefill, String> {
    let tokenizer = model.tokenizer();
    let image_pad = tokenizer
        .special_token_id("image_pad")
        .ok_or("Sophon tokenizer has no image token")?;
    let video_pad = tokenizer
        .special_token_id("video_pad")
        .ok_or("Sophon tokenizer has no video token")?;
    let mut encoder = VisionEncoder::from_source(source, pool)?;
    let image_grids = images
        .iter()
        .map(|image| {
            qwen_smart_resize(
                image.width() as usize,
                image.height() as usize,
                &encoder.config,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let expanded = expand_ids(tokenizer, ids, video)?;
    let counts: Vec<_> = image_grids.iter().map(|grid| grid.token_count()).collect();
    let expanded = expand_vision_placeholders(&expanded, image_pad, &counts)?;
    let mapped: Vec<_> = expanded
        .iter()
        .map(|&id| if id == video_pad { image_pad } else { id })
        .collect();
    encoder.precompute();
    let mut scratch = VisionScratchpad::new(&encoder.config);
    let mut image_iter = images.iter().zip(image_grids);
    let mut pairs = video.frames.chunks(2);
    let mut media = Vec::new();
    let mut layers = [Vec::new(), Vec::new(), Vec::new()];
    let mut grids = Vec::new();
    for &id in ids {
        let encoded_grid = if id == video_pad {
            let frames = pairs.next().ok_or("missing video frame pair")?;
            let first = normalize(&frames[0], &[0.5; 3], &[0.5; 3]);
            let second = frames
                .get(1)
                .map(|frame| normalize(frame, &[0.5; 3], &[0.5; 3]));
            encoder.encode_pair(
                &first,
                second.as_deref().unwrap_or(&first),
                frames[0].width() as usize,
                frames[0].height() as usize,
                &mut scratch,
            )?
        } else if id == image_pad {
            let (image, grid) = image_iter.next().ok_or("missing image for placeholder")?;
            let pixels = normalize(
                &resize(&image.to_rgb8(), grid.image_width(), grid.image_height())?,
                &encoder.config.image_mean,
                &encoder.config.image_std,
            );
            encoder.encode_pair(
                &pixels,
                &pixels,
                grid.image_width(),
                grid.image_height(),
                &mut scratch,
            )?
        } else {
            continue;
        };
        grids.push((encoded_grid.grid_h, encoded_grid.grid_w));
        let stride = scratch.projected.len();
        if stride == 0 || scratch.deepstack.len() != layers.len() * stride {
            return Err("Sophon vision projector returned an invalid DeepStack shape".into());
        }
        media.extend_from_slice(&scratch.projected);
        for (layer, data) in layers
            .iter_mut()
            .zip(scratch.deepstack.chunks_exact(stride))
        {
            layer.extend_from_slice(data);
        }
    }
    let mut embeddings = model.embed_tokens(&expanded)?;
    let deepstack = inject_qwen_media_embeddings(
        &mapped,
        image_pad,
        &mut embeddings,
        &media,
        &layers.concat(),
        model.config().n_embd,
    )?;
    let positions = build_qwen3_media_positions(&mapped, image_pad, &grids)?;
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::usize_values(
        "sophon.video.positions",
        &[positions.len(), 4],
        positions.as_flattened(),
    ));
    Ok(Prefill {
        ids: expanded,
        embeddings,
        deepstack,
        positions,
    })
}

pub(crate) fn resize(frame: &RgbImage, width: usize, height: usize) -> Result<RgbImage, String> {
    let bytes = crate::models::gemma4::vision::resize_bicubic_pillow(
        frame.as_raw(),
        frame.width() as usize,
        frame.height() as usize,
        width,
        height,
    )?;
    RgbImage::from_raw(width as u32, height as u32, bytes)
        .ok_or("invalid resized video frame".into())
}

fn normalize(frame: &RgbImage, mean: &[f32; 3], std: &[f32; 3]) -> Vec<f32> {
    frame
        .as_raw()
        .iter()
        .enumerate()
        .map(|(i, &v)| (f32::from(v) / 255.0 - mean[i % 3]) / std[i % 3])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_and_geometry_match_pinned_video_processor() {
        assert_eq!(sample_frames(10, 24.0).unwrap(), [0, 3, 6, 9]);
        assert_eq!(sample_frames(16, 4.0).unwrap(), [0, 2, 4, 6, 9, 11, 13, 15]);
        assert_eq!(sample_frames(3, 2.0).unwrap(), [0, 1, 2]);
        assert_eq!(patch_timestamps(&[0, 1, 2], 2.0), [0.25, 1.0]);
        assert_eq!(resized_dimensions(32, 32, 4).unwrap(), (32, 32));
        assert_eq!(resized_dimensions(32, 32, 2).unwrap(), (64, 64));
        assert!(resized_dimensions(31, 32, 4).is_err());
    }

    #[test]
    fn timestamp_text_preserves_attachment_order() {
        let video = VideoInput {
            frames: vec![],
            timestamps: vec![0.25, 1.25],
        };
        let text = prompt_text(
            "Compare <|vision_start|><|video_pad|><|vision_end|> with <|image_pad|> and <|audio|>.",
            1,
            &video,
        )
        .unwrap();
        assert_eq!(text, format!("Compare <0.2 seconds>{VIDEO_SLOT}<1.2 seconds>{VIDEO_SLOT} with <|image_pad|> and <|audio|>."));
        assert_eq!(
            prompt_text("Which color?", 1, &video).unwrap(),
            format!("{IMAGE_SLOT}<0.2 seconds>{VIDEO_SLOT}<1.2 seconds>{VIDEO_SLOT}Which color?")
        );
        assert!(prompt_text(IMAGE_PAD, 0, &video).is_err());
    }
}
