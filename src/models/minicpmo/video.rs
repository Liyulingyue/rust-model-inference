//! Offline frame sampling. A frame uses one overview with no image ID or slices.
use super::{user_offset, vision, Prefill, IMAGE, QUERIES, WIDTH};
use crate::core::tensor::TensorSource;
use crate::models::qwen3::{qwen_text_positions, Qwen3Model};
use crate::{BPETokenizer, ComputePool};
use std::sync::Arc;

pub const PROFILE: &str = "minicpmo";
const LIMIT: usize = 8;

pub fn sample(total: usize, fps: f64) -> Result<(Vec<usize>, Vec<f64>), String> {
    if total == 0 || !fps.is_finite() || fps <= 0. {
        return Err("MiniCPM-o needs a video with a positive frame rate".into());
    }
    let count = ((total as f64 / fps).ceil() as usize)
        .clamp(1, LIMIT)
        .min(total);
    let indices = (0..count)
        .map(|i| ((i * 2 + 1) as u128 * total as u128 / (2 * count) as u128) as usize)
        .collect::<Vec<_>>();
    let timestamps = indices.iter().map(|&i| i as f64 / fps).collect();
    Ok((indices, timestamps))
}

pub fn check_budget(count: usize, len: usize, budget: usize) -> Result<(), String> {
    if !(1..=LIMIT).contains(&count) || len.saturating_add(count * (QUERIES + 2)) > budget {
        return Err("MiniCPM-o video frames exceed the prompt budget".into());
    }
    Ok(())
}

pub fn prepare(
    model: &Qwen3Model,
    t: &BPETokenizer,
    projector: &dyn TensorSource,
    prompt: &[u32],
    frames: &[image::RgbImage],
    pool: &Arc<ComputePool>,
) -> Result<Prefill, String> {
    check_budget(frames.len(), prompt.len(), model.config().n_ctx)?;
    let at = user_offset(t, prompt)?;
    let mut ids = prompt[..at].to_vec();
    for _ in frames {
        ids.push(IMAGE);
        ids.extend(std::iter::repeat_n(0, QUERIES));
        ids.push(IMAGE + 1);
    }
    ids.extend_from_slice(&prompt[at..]);
    let mut embeddings = model.embed_tokens(&ids)?;
    for (i, frame) in frames.iter().enumerate() {
        let start = at + i * (QUERIES + 2) + 1;
        embeddings[start * WIDTH..(start + QUERIES) * WIDTH]
            .copy_from_slice(&encode_frame(projector, frame, pool)?);
    }
    Ok(Prefill {
        positions: qwen_text_positions(ids.len()),
        tokens: ids,
        embeddings,
    })
}

pub(super) fn encode_frame(
    projector: &dyn TensorSource,
    frame: &image::RgbImage,
    pool: &Arc<ComputePool>,
) -> Result<Vec<f32>, String> {
    let size = crate::models::minicpmv::slicing::slice_grid(
        crate::models::minicpmv::ImageSize {
            width: frame.width() as usize,
            height: frame.height() as usize,
        },
        448,
        14,
        1,
    )
    .overview_size;
    if size.width > 980 || size.height > 980 {
        return Err("MiniCPM-o video aspect ratio exceeds position table".into());
    }
    let tile = image::imageops::resize(
        frame,
        size.width as u32,
        size.height as u32,
        image::imageops::FilterType::CatmullRom,
    );
    vision::encode(projector, &tile, pool)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn samples_stay_ordered_and_bounded() {
        assert_eq!(sample(60, 30.).unwrap().0, [15, 45]);
        assert_eq!(sample(1, 30.).unwrap().0, [0]);
        let (ids, _) = sample(7200, 24.).unwrap();
        assert_eq!(ids.len(), 8);
        assert!(ids.windows(2).all(|pair| pair[1] > pair[0]));
        assert!(sample(0, 2.).is_err());
        assert!(check_budget(2, 22, 153).is_err());
    }
}
