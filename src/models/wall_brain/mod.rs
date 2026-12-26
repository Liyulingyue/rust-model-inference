//! Wall-Brain is a dense Qwen3.5 checkpoint with a paired Qwen3-VL processor.

use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::qwen3::vision::media::inject_qwen_media_embeddings;
use crate::models::qwen35::{
    build_qwen35_positions,
    vision::{VisionEncoder, VisionScratchpad},
    Qwen35Model, VisionGrid,
};
use crate::ops::generation_runtime::VideoInput;
use image::{ImageReader, RgbImage};
use std::io::Cursor;
use std::sync::Arc;

mod weights;
pub use weights::is_model;
pub(crate) use weights::{load, validate_components};
use weights::{IMAGE, VIDEO};
const FACTOR: usize = 32;

#[cfg(feature = "parity-trace")]
pub(crate) fn outer_trace_scope() -> crate::models::qwen35::trunk::trace::OuterTraceScope {
    crate::models::qwen35::trunk::trace::OuterTraceScope::new("wall_brain.")
}

pub(crate) fn user_prompt(
    text: &str,
    images: usize,
    video: Option<&VideoInput>,
) -> Result<String, String> {
    if let Some(video) = video {
        if images != 0 {
            return Err("use separate requests for images and video".into());
        }
        return crate::models::sophon_realtime::video::prompt_text(text, 0, video);
    }
    if text.contains("<|image_pad|>") || text.contains("<|video_pad|>") {
        return Err("media placeholders require matching attachments".into());
    }
    Ok("<|vision_start|><|image_pad|><|vision_end|>".repeat(images) + text)
}

// Transformers rounds spatial ties to even and pads odd clips before testing the pixel budget.
pub(crate) fn resized_dimensions(
    w: usize,
    h: usize,
    frames: Option<usize>,
) -> Result<(usize, usize), String> {
    let (n, padded, min, max) = match frames {
        Some(n) if n > 0 && n <= 768 && w.min(h) >= FACTOR => {
            (n, n.next_multiple_of(2), 4096., 25165824.)
        }
        Some(_) => return Err("invalid video frame count or dimensions".into()),
        None => (1, 1, 1024., 1048576.),
    };
    if w.min(h) == 0 || w.max(h) as f64 / w.min(h) as f64 > 200. {
        return Err("media dimensions must be positive with an aspect ratio at most 200".into());
    }
    let step = FACTOR as f64;
    let (w, h) = (w as f64, h as f64);
    let round = |v: f64| (v / step).round_ties_even() * step;
    let area = round(w) * round(h) * padded as f64;
    let pixels = w * h * n as f64;
    let resize = |v: f64| {
        if area > max {
            (v / (pixels / max).sqrt() / step).floor().max(1.) * step
        } else if area < min {
            (v * (min / pixels).sqrt() / step).ceil() * step
        } else {
            round(v)
        }
    };
    Ok((resize(w) as usize, resize(h) as usize))
}

fn video_grid(video: &VideoInput) -> Result<VisionGrid, String> {
    let first = video.frames.first().ok_or("empty video")?;
    if video.frames.len() > 768
        || video.timestamps.iter().any(|&t| !t.is_finite() || t < 0.)
        || video.frames.len().div_ceil(2) != video.timestamps.len()
        || video
            .frames
            .iter()
            .any(|frame| frame.dimensions() != first.dimensions())
    {
        return Err("video frames and timestamps do not match".into());
    }
    VisionGrid::from_image_size(1, first.width() as usize, first.height() as usize, 16, 2)
}

pub(crate) struct Plan {
    pub ids: Vec<u32>,
    grids: Vec<VisionGrid>,
    pad: u32,
}

impl Plan {
    pub(crate) fn new(
        ids: &[u32],
        images: &[Vec<u8>],
        video: Option<&VideoInput>,
    ) -> Result<Self, String> {
        let (pad, grids) = if let Some(clip) = video {
            if !images.is_empty() || ids.contains(&IMAGE) {
                return Err("use separate requests for images and video".into());
            }
            (VIDEO, vec![video_grid(clip)?; clip.timestamps.len()])
        } else {
            if ids.contains(&VIDEO) {
                return Err("video placeholder requires an attached video".into());
            }
            let mut grids = Vec::with_capacity(images.len());
            for bytes in images {
                let (w, h) = ImageReader::new(Cursor::new(bytes))
                    .with_guessed_format()
                    .map_err(|e| e.to_string())?
                    .into_dimensions()
                    .map_err(|e| e.to_string())?;
                let (w, h) = resized_dimensions(w as usize, h as usize, None)?;
                grids.push(VisionGrid::from_image_size(1, w, h, 16, 2)?);
            }
            (IMAGE, grids)
        };
        let counts: Vec<_> = grids.iter().map(|g| g.token_count()).collect();
        if counts.iter().sum::<usize>() > 12288 {
            return Err("Wall-Brain request exceeds the 12288 vision token budget".into());
        }
        let ids = crate::prompt::jinja::expand_vision_placeholders(ids, pad, &counts)?;
        Ok(Self { ids, grids, pad })
    }

    pub(crate) fn encode(
        &self,
        source: &dyn TensorSource,
        images: &[Vec<u8>],
        video: Option<&VideoInput>,
        pool: &Arc<ComputePool>,
    ) -> Result<Vec<f32>, String> {
        let encoder = VisionEncoder::from_source(source, pool.clone())?;
        let mut scratch = VisionScratchpad::new(&encoder.config);
        let mut projected = Vec::new();
        let normalize = |frame: &RgbImage| {
            frame
                .as_raw()
                .iter()
                .map(|&v| f32::from(v) / 127.5 - 1.)
                .collect::<Vec<_>>()
        };
        for (i, grid) in self.grids.iter().enumerate() {
            let (w, h) = (grid.image_width(), grid.image_height());
            let (a, b) = if let Some(clip) = video {
                let a = normalize(&clip.frames[2 * i]);
                (a, clip.frames.get(2 * i + 1).map(normalize))
            } else {
                let frame = image::load_from_memory(&images[i])
                    .map_err(|e| e.to_string())?
                    .into_rgb8();
                (
                    normalize(&crate::models::sophon_realtime::video::resize(
                        &frame, w, h,
                    )?),
                    None,
                )
            };
            let actual = encoder.encode_pair_f32_gelu(
                &a,
                b.as_deref().unwrap_or(&a),
                w,
                h,
                &mut scratch,
                pool,
            )?;
            if &actual != grid || scratch.projected.len() != 4096 * grid.token_count() {
                return Err("Wall-Brain projection does not match the requested grid".into());
            }
            projected.extend_from_slice(&scratch.projected);
        }
        Ok(projected)
    }

    pub(crate) fn prefill(
        self,
        model: &Qwen35Model<'_>,
        projected: &[f32],
    ) -> Result<(Vec<u32>, Option<Vec<f32>>, Vec<[usize; 4]>), String> {
        let mut embeddings = model.embed_tokens(&self.ids)?;
        inject_qwen_media_embeddings(
            &self.ids,
            self.pad,
            &mut embeddings,
            projected,
            &[],
            model.config.n_embd,
        )?;
        let (positions, _) = build_qwen35_positions(&self.ids, Some(self.pad), &self.grids)?;
        Ok((self.ids, Some(embeddings), positions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    #[test]
    fn wall_brain_processor_rounds_ties_and_checks_pixel_budgets() {
        for (w, h, frames, expected) in [
            (80, 112, None, (64, 128)),
            (10, 10, None, (32, 32)),
            (2300, 1400, None, (1312, 768)),
            (1600, 900, Some(17), (1600, 896)),
            (32, 32, Some(1), (64, 64)),
        ] {
            assert_eq!(resized_dimensions(w, h, frames).unwrap(), expected);
        }
        for (w, h, n) in [
            (0, 64, None),
            (201, 1, None),
            (31, 32, Some(4)),
            (32, 32, Some(769)),
        ] {
            assert!(resized_dimensions(w, h, n).is_err());
        }
    }

    #[test]
    fn wall_brain_expands_each_grid_and_tracks_logical_positions() {
        let mut images = Vec::new();
        for w in [64, 96] {
            let mut buffer = Cursor::new(Vec::new());
            RgbImage::new(w, 64)
                .write_to(&mut buffer, image::ImageFormat::Png)
                .unwrap();
            images.push(buffer.into_inner());
        }
        let plan = Plan::new(&[1, IMAGE, 2, IMAGE, 3], &images, None).unwrap();
        assert_eq!(
            plan.ids,
            [1, IMAGE, IMAGE, IMAGE, IMAGE, 2, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, 3]
        );
        let (positions, next) =
            build_qwen35_positions(&plan.ids, Some(IMAGE), &plan.grids).unwrap();
        assert_eq!(positions[4], [1, 2, 2, 0]);
        assert_eq!(positions[11], [4, 5, 6, 0]);
        assert_eq!(next, 8);
        assert!(Plan::new(&[IMAGE], &images, None).is_err());
        assert!(Plan::new(&[IMAGE], &[vec![0, 1, 2]], None).is_err());
    }

    #[test]
    fn wall_brain_media_keeps_distinct_images_and_odd_frame_timestamps() {
        let prompt = user_prompt("Compare", 2, None).unwrap();
        assert_eq!(
            prompt,
            "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>Compare"
        );
        let video = VideoInput {
            frames: vec![RgbImage::new(96, 64); 3],
            timestamps: vec![0.25, 1.0],
        };
        let prompt = user_prompt("Describe", 0, Some(&video)).unwrap();
        assert_eq!(prompt, "<0.2 seconds><|vision_start|><|video_pad|><|vision_end|><1.0 seconds><|vision_start|><|video_pad|><|vision_end|>Describe");
        assert_eq!(video_grid(&video).unwrap().token_count(), 6);
        assert!(user_prompt("mixed", 1, Some(&video)).is_err());
        assert!(user_prompt("<|image_pad|>", 0, None).is_err());
        assert!(user_prompt("<|video_pad|>", 0, None).is_err());
    }

    #[test]
    fn wall_brain_rejects_empty_or_mismatched_video() {
        let mut video = VideoInput {
            frames: vec![],
            timestamps: vec![],
        };
        assert!(video_grid(&video).is_err());
        video.frames.push(RgbImage::new(64, 64));
        assert!(video_grid(&video).is_err());
        video.timestamps.push(0.0);
        video.frames.push(RgbImage::new(32, 64));
        assert!(video_grid(&video).is_err());
    }
}
