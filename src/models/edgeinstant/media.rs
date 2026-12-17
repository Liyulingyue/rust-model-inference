use super::{audio, WIDTH};
use crate::app::media::{decode_image_bytes, normalize_resized_image};
use crate::app::text::RuntimeOptions;
use crate::core::tensor::load_f32_tensor;
use crate::models::qwen35::{
    build_qwen35_positions,
    vision::{
        clip_config::ClipVisionConfig, qwen_smart_resize, VisionEncoder, VisionGrid,
        VisionScratchpad,
    },
};
use crate::ops::generation_runtime::{GenerationRequest, VideoInput};
use image::DynamicImage;
use std::ops::Range;

const IMAGE: u32 = 248056;
const VIDEO: u32 = 248057;
const AUDIO: u32 = 248076;

pub(crate) fn user_prompt(
    prompt: &str,
    audios: usize,
    images: usize,
    video: Option<&VideoInput>,
) -> Result<String, String> {
    let mut text = "<|vision_start|><|image_pad|><|vision_end|>".repeat(images);
    if let Some(v) = video {
        for t in &v.timestamps {
            text.push_str(&format!(
                "<{t:.1} seconds><|vision_start|><|video_pad|><|vision_end|>"
            ));
        }
    }
    if audios > 0 {
        text.push_str(&"<|audio_start|><|audio_pad|><|audio_end|>".repeat(audios));
        if images == 0 && video.is_none() && audios == 1 {
            if !prompt.trim().is_empty() {
                text.push('\n');
                text.push_str(prompt.trim());
            }
            return Ok(text);
        }
    } else if !text.is_empty() && !prompt.is_empty() {
        text.push('\n');
    }
    text.push_str(prompt);
    Ok(text)
}

struct Patch {
    range: Range<usize>,
    grid: VisionGrid,
    first: DynamicImage,
    second: Option<DynamicImage>,
}

pub(super) struct Plan {
    pub ids: Vec<u32>,
    pub positions: Vec<[usize; 4]>,
    pub next: usize,
    patches: Vec<Patch>,
    clips: Vec<Range<usize>>,
}

impl Plan {
    pub(super) fn last_clip(&self) -> Option<Range<usize>> {
        self.clips.last().cloned()
    }
    pub fn new(
        opts: &RuntimeOptions,
        r: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Self, String> {
        let mut ids = Vec::new();
        let mut grids = Vec::new();
        let mut patches = Vec::new();
        let mut clips = Vec::new();
        let mut images = r.images.iter();
        let mut frames = r
            .video
            .as_ref()
            .map(|v| v.frames.chunks(2))
            .into_iter()
            .flatten();
        let mut waves = audio.iter();
        let mut vision_count = 0;
        if r.video.as_ref().is_some_and(|v| {
            v.frames.is_empty() || v.frames.len().div_ceil(2) != v.timestamps.len()
        }) {
            return Err("Expected one EdgeInstant timestamp per frame pair".into());
        }
        let limit = opts
            .max_context
            .min(262144)
            .checked_sub(r.max_new_tokens)
            .ok_or("output exceeds context limit")?;
        if r.token_ids.is_empty() || r.token_ids.len() > limit {
            return Err("empty prompt or prompt exceeds context limit".into());
        }
        for (i, &id) in r.token_ids.iter().enumerate() {
            if !matches!(id, IMAGE | VIDEO | AUDIO) {
                if id as usize >= opts.tokenizer.vocab_size() {
                    return Err("Invalid token ID".into());
                }
                ids.push(id);
                continue;
            }
            let source = opts
                .mmproj
                .as_deref()
                .ok_or("EdgeInstant media requires --mmproj")?;
            let (left, right) = if id == AUDIO {
                (248070, 248071)
            } else {
                (248053, 248054)
            };
            if i == 0 || r.token_ids[i - 1] != left || r.token_ids.get(i + 1) != Some(&right) {
                return Err("Malformed EdgeInstant media delimiters".into());
            }
            let start = ids.len();
            let n = if id == AUDIO {
                let n = audio::tokens(waves.next().ok_or("Missing audio attachment")?)?;
                clips.push(start..start + n);
                n
            } else {
                let mut config = ClipVisionConfig::from_source(source)?;
                let (first, second) = if id == VIDEO {
                    config.image_min_pixels = 1024;
                    config.image_max_pixels = 65536;
                    let pair = frames.next().ok_or("Missing video frame pair")?;
                    (
                        DynamicImage::ImageRgb8(pair[0].clone()),
                        pair.get(1).cloned().map(DynamicImage::ImageRgb8),
                    )
                } else {
                    (
                        decode_image_bytes(images.next().ok_or("Missing image attachment")?)?,
                        None,
                    )
                };
                let grid =
                    qwen_smart_resize(first.width() as usize, first.height() as usize, &config)?;
                let n = grid.token_count();
                vision_count += n;
                if vision_count > 2048 {
                    return Err("EdgeInstant request exceeds 2048 vision tokens".into());
                }
                grids.push(grid);
                patches.push(Patch {
                    range: start..start + n,
                    grid,
                    first,
                    second,
                });
                n
            };
            if start + n > limit {
                return Err("Expanded media exceeds context limit".into());
            }
            ids.resize(start + n, id);
        }
        if images.next().is_some() || frames.next().is_some() || waves.next().is_some() {
            return Err("EdgeInstant media count does not match placeholders".into());
        }
        if ids.len() > limit {
            return Err("Expanded prompt exceeds context limit".into());
        }
        // Each timestamp is followed by one spatial grid. Both pad kinds
        // advance M-RoPE by max(height,width); audio uses plain text positions.
        let spatial: Vec<_> = ids
            .iter()
            .map(|&id| if id == VIDEO { IMAGE } else { id })
            .collect();
        let (positions, next) = build_qwen35_positions(&spatial, Some(IMAGE), &grids)?;

        Ok(Self {
            ids,
            positions,
            next,
            patches,
            clips,
        })
    }

    pub fn inject(
        &self,
        opts: &RuntimeOptions,
        waves: &[Vec<f32>],
        emb: &mut [f32],
        speech: Option<&super::Voice>,
    ) -> Result<(), String> {
        let Some(source) = opts.mmproj.as_deref() else {
            return Ok(());
        };
        if !self.patches.is_empty() {
            let encoder = VisionEncoder::from_source(source, opts.pool.clone())?;
            let mut scratch = VisionScratchpad::new(&encoder.config);
            for patch in &self.patches {
                let w = patch.grid.image_width();
                let h = patch.grid.image_height();
                let normalize = |x| {
                    normalize_resized_image(
                        x,
                        w,
                        h,
                        &encoder.config.image_mean,
                        &encoder.config.image_std,
                    )
                };
                let a = normalize(&patch.first)?;
                let b = patch.second.as_ref().map(normalize).transpose()?;
                let grid = encoder.encode_pair_f32_gelu(
                    &a,
                    b.as_deref().unwrap_or(&a),
                    w,
                    h,
                    &mut scratch,
                    &opts.pool,
                )?;
                if grid != patch.grid || scratch.projected.len() != patch.range.len() * WIDTH {
                    return Err("EdgeInstant merger shape mismatch".into());
                }
                emb[patch.range.start * WIDTH..patch.range.end * WIDTH]
                    .copy_from_slice(&scratch.projected);
            }
        }
        if !waves.is_empty() {
            let special = load_f32_tensor(source, "audio_special.weight", &[2048, 3])?;
            for (&id, row) in self
                .ids
                .iter()
                .zip(emb.as_chunks_mut::<WIDTH>().0.iter_mut())
            {
                let i = match id {
                    248070 => 0,
                    248071 => 1,
                    _ => continue,
                };
                crate::ops::vec_add_into(&special[i * WIDTH..(i + 1) * WIDTH], row);
            }
            for (range, wave) in self.clips.iter().zip(waves) {
                let rows = if let Some(voice) = speech {
                    voice.encode_wave(source, wave, 100)?
                } else {
                    audio::encode(source, wave, &opts.pool)?
                };
                if rows.len() != range.len() * WIDTH {
                    return Err("EdgeInstant audio projector shape mismatch".into());
                }
                emb[range.start * WIDTH..range.end * WIDTH].copy_from_slice(&rows);
            }
        }
        Ok(())
    }
}

/// Sample at 2 Hz over presentation time. For a tie use the earliest frame
/// with that timestamp. The temporal convolution duplicates a final odd frame.
pub(crate) fn video_samples(meta: &serde_json::Value) -> Result<(Vec<usize>, Vec<f64>), String> {
    let parse = |v: &serde_json::Value| v.as_str()?.parse::<f64>().ok().filter(|t| t.is_finite());
    let times = meta["frames"]
        .as_array()
        .ok_or("Missing video frames")?
        .iter()
        .map(|f| parse(&f["best_effort_timestamp_time"]).ok_or("Missing video frame timestamp"))
        .collect::<Result<Vec<_>, _>>()?;
    if times.is_empty() || times.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err("Video presentation timestamps must be ordered".into());
    }
    let origin = parse(&meta["format"]["start_time"])
        .or_else(|| parse(&meta["streams"][0]["start_time"]))
        .unwrap_or(times[0]);
    let duration = parse(&meta["format"]["duration"])
        .filter(|&t| t > 0.)
        .ok_or("Missing video duration")?;
    let n = ((duration * 2.).ceil() as usize).max(2).min(times.len());
    if n > 768 {
        return Err("EdgeInstant video exceeds 768 sampled frames".into());
    }
    let mut indices = Vec::with_capacity(n);
    let last = times[times.len() - 1];
    for i in 0..n {
        let target = if i + 1 == n {
            last
        } else {
            times[0] + i as f64 * ((last - times[0]) / (n - 1) as f64)
        };
        let right = times.partition_point(|&t| t < target).min(times.len() - 1);
        let left = right.saturating_sub(1);
        let t = if target - times[left] <= times[right] - target {
            times[left]
        } else {
            times[right]
        };
        let index = times.partition_point(|&v| v < t);
        if indices.last() != Some(&index) {
            indices.push(index);
        }
    }
    let timestamps = indices
        .chunks(2)
        .map(|pair| {
            let a = times[pair[0]] - origin;
            let b = times[pair[pair.len() - 1]] - origin;
            (a + b) / 2.
        })
        .collect();
    Ok((indices, timestamps))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn timestamps_deduplicate_ties_and_pad_odd_frames() {
        let frames =
            ["1", "1.25", "1.25", "1.75", "2"].map(|t| json!({"best_effort_timestamp_time":t}));
        let meta = json!({"format":{"duration":"1.5","start_time":"1"}, "frames": frames});
        let (indices, times) = video_samples(&meta).unwrap();
        assert_eq!(indices, [0, 1, 4]);
        assert_eq!(times, [0.125, 1.0]);
        let mut bad = meta;
        bad["frames"][2]["best_effort_timestamp_time"] = json!("0");
        assert!(video_samples(&bad).is_err());
    }
    #[test]
    fn single_audio_question_matches_processor() {
        let audio = "<|audio_start|><|audio_pad|><|audio_end|>";
        assert_eq!(
            user_prompt("  sound? ", 1, 0, None).unwrap(),
            format!("{audio}\nsound?")
        );
        assert_eq!(user_prompt("", 1, 0, None).unwrap(), audio);
        assert_eq!(
            user_prompt("red?", 0, 1, None).unwrap(),
            "<|vision_start|><|image_pad|><|vision_end|>\nred?"
        );
    }
}
