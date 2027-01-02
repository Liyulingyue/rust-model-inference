//! MiniCPM-o 5.5 (Qwen3.5 MoE) language sessions, canvas M-RoPE and media.
use super::{audio, user_offset_for};
use crate::app::text::RuntimeOptions;
use crate::compute::ComputePolicy;
use crate::core::scratchpad::KvFormat;
use crate::core::tensor::TensorSource;
use crate::core::tokenizer::BPETokenizer;
use crate::models::minicpmv::slicing::{align_round, slice_grid, ImageSize, SliceBox};
use crate::models::minicpmv::{encode_tile, MiniCpmV47Scratch, MiniCpmV47Weights};
use crate::models::qwen35::trunk::session::resident::{DecoderCache, Lease, Output};
use crate::models::qwen35::{Qwen35Model, Qwen35Session};
use crate::ops::generation_runtime::{
    Finish, Flow, GeneratedText, GenerationRequest, TextRuntime, TokenSink,
};
use crate::ops::sampling::{apply_repetition_penalty, sample_greedy_or_temperature};
use std::ops::Range;
use std::sync::{Arc, Mutex};

pub(super) const WIDTH: usize = 2048;
const IMAGE: u32 = 248078;
const IMAGE_END: u32 = 248079;
const IMAGE_ID: u32 = 248090;
const SLICE: u32 = 248088;
const SLICE_END: u32 = 248089;
const IM_START: u32 = 248045;
const UNK: u32 = 248077;
const AUDIO_MARKER: u32 = 248096;
const AUDIO_START: u32 = 248070;
const AUDIO_PAD: u32 = 248077;
const AUDIO_END: u32 = 248071;
const NEWLINE: u32 = 198;
const PATCH: usize = 14;
const MERGE: usize = 4;
const SLICE_ALIGN: usize = PATCH * MERGE;
const MAX_SLICES: usize = 9;

pub struct Prefill {
    pub tokens: Vec<u32>,
    pub embeddings: Vec<f32>,
    pub positions: Vec<[usize; 4]>,
}

struct TilePlan {
    range: Range<usize>,
    size: ImageSize,
    crop: Option<SliceBox>,
}

struct ImagePlan {
    group_start: usize,
    group_end: usize,
    overview_grid: (usize, usize),
    slice_grid: (usize, usize),
    rows: usize,
    cols: usize,
    slices: Vec<Range<usize>>,
    tiles: Vec<TilePlan>,
}

fn tile_tokens(size: ImageSize) -> usize {
    let nx = size.width / PATCH;
    let ny = size.height / PATCH;
    (nx / MERGE) * (ny / MERGE)
}

fn llm_grid(size: ImageSize) -> (usize, usize) {
    (size.height / PATCH / MERGE, size.width / PATCH / MERGE)
}

fn push_visual(ids: &mut Vec<u32>, size: ImageSize) -> Result<Range<usize>, String> {
    let count = tile_tokens(size);
    if count == 0 {
        return Err("MiniCPM-o image tile has no visual tokens".into());
    }
    let start = ids.len();
    ids.extend(std::iter::repeat_n(UNK, count));
    Ok(start..ids.len())
}

fn push_image_id(tokenizer: &BPETokenizer, ids: &mut Vec<u32>, index: usize) {
    ids.push(IMAGE_ID);
    ids.extend(tokenizer.encode(&index.to_string(), Default::default()));
    ids.push(IMAGE_ID + 1);
}

fn check_grid(grid: &crate::models::minicpmv::slicing::SliceInstructions) -> Result<(), String> {
    let bad = |size: ImageSize| {
        size.width == 0 || size.height == 0 || size.width > 980 || size.height > 980
    };
    if bad(grid.overview_size)
        || grid
            .slices
            .iter()
            .any(|b| b.width > 980 || b.height > 980 || b.width == 0 || b.height == 0)
    {
        return Err("MiniCPM-o image aspect ratio exceeds position grid".into());
    }
    Ok(())
}

fn layout_images(
    tokenizer: &BPETokenizer,
    prompt: &[u32],
    images: &[image::DynamicImage],
    budget: usize,
) -> Result<(Vec<u32>, Vec<ImagePlan>), String> {
    let marked = prompt.contains(&IMAGE);
    if marked {
        let markers = prompt.iter().filter(|&&id| id == IMAGE).count();
        if markers != images.len() {
            return Err(format!(
                "MiniCPM-o expected {} image attachments, found {markers} markers",
                images.len()
            ));
        }
    }
    let mut at = if marked {
        0
    } else {
        user_offset_for(tokenizer, prompt, IM_START)?
    };
    if prompt.len() > budget {
        return Err("MiniCPM-o text exceeds context budget".into());
    }
    let mut ids = Vec::new();
    let mut plans = Vec::with_capacity(images.len());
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
            SLICE_ALIGN,
            MAX_SLICES,
        );
        check_grid(&grid)?;
        push_image_id(tokenizer, &mut ids, index);
        let group_start = ids.len();
        ids.push(IMAGE);
        let overview = push_visual(&mut ids, grid.overview_size)?;
        ids.push(IMAGE_END);
        let mut tiles = vec![TilePlan {
            range: overview,
            size: grid.overview_size,
            crop: None,
        }];
        let slice_size = grid
            .slices
            .first()
            .map(|first| ImageSize {
                width: first.width,
                height: first.height,
            })
            .unwrap_or(ImageSize::ZERO);
        let rows = if grid.has_slices() {
            grid.grid_size.height
        } else {
            0
        };
        let cols = if grid.has_slices() {
            grid.grid_size.width
        } else {
            0
        };
        let mut slices = Vec::with_capacity(grid.slices.len());
        for (slice_index, slice) in grid.slices.iter().enumerate() {
            if cols > 0 && slice_index > 0 && slice_index % cols == 0 {
                ids.push(NEWLINE);
            }
            ids.push(SLICE);
            let range = push_visual(&mut ids, slice_size)?;
            ids.push(SLICE_END);
            slices.push(range.clone());
            tiles.push(TilePlan {
                range,
                size: slice_size,
                crop: Some(*slice),
            });
        }
        let group_end = ids.len();
        if ids.len() > budget {
            return Err("MiniCPM-o image tokens exceed the context budget".into());
        }
        plans.push(ImagePlan {
            group_start,
            group_end,
            overview_grid: llm_grid(grid.overview_size),
            slice_grid: if grid.has_slices() {
                llm_grid(slice_size)
            } else {
                (0, 0)
            },
            rows,
            cols,
            slices,
            tiles,
        });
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

fn layout_frames(
    tokenizer: &BPETokenizer,
    prompt: &[u32],
    frames: &[image::RgbImage],
    budget: usize,
) -> Result<(Vec<u32>, Vec<ImagePlan>), String> {
    if !(1..=8).contains(&frames.len()) {
        return Err("MiniCPM-o video frames exceed the prompt budget".into());
    }
    super::verify_images_for(prompt, 0, IMAGE)?;
    let at = user_offset_for(tokenizer, prompt, IM_START)?;
    let mut ids = prompt[..at].to_vec();
    let mut plans = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let grid = slice_grid(
            ImageSize {
                width: frame.width() as usize,
                height: frame.height() as usize,
            },
            448,
            SLICE_ALIGN,
            1,
        );
        check_grid(&grid)?;
        push_image_id(tokenizer, &mut ids, index);
        let start = ids.len();
        ids.push(IMAGE);
        let range = push_visual(&mut ids, grid.overview_size)?;
        ids.push(IMAGE_END);
        plans.push(ImagePlan {
            group_start: start,
            group_end: ids.len(),
            overview_grid: llm_grid(grid.overview_size),
            slice_grid: (0, 0),
            rows: 0,
            cols: 0,
            slices: Vec::new(),
            tiles: vec![TilePlan {
                range,
                size: grid.overview_size,
                crop: None,
            }],
        });
        if ids.len() > budget {
            return Err("MiniCPM-o video frames exceed the prompt budget".into());
        }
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

fn stretch(index: usize, count: usize, canvas: usize) -> usize {
    if count <= 1 || canvas <= 1 {
        return 0;
    }
    align_round(index as f64 * (canvas - 1) as f64 / (count - 1) as f64).max(0) as usize
}

fn structural_gap(ids: &[u32]) -> bool {
    ids.iter()
        .all(|&id| matches!(id, NEWLINE | IMAGE | IMAGE_END | SLICE | SLICE_END))
}

fn canvas_positions(ids: &[u32], plans: &[ImagePlan]) -> Vec<[usize; 4]> {
    let mut positions = vec![[0; 4]; ids.len()];
    let mut cursor = 0usize;
    let mut pos = 0usize;
    let mut index = 0usize;
    while index < plans.len() {
        let group_start = plans[index].group_start;
        while cursor < group_start {
            positions[cursor] = [pos, pos, pos, 0];
            pos += 1;
            cursor += 1;
        }
        let mut end = index + 1;
        while end < plans.len() {
            let gap_start = plans[end - 1].group_end;
            let gap_end = plans[end].group_start;
            if gap_start <= gap_end && structural_gap(&ids[gap_start..gap_end]) {
                end += 1;
            } else {
                break;
            }
        }
        let mut frame_cursor = group_start;
        for plan in &plans[index..end] {
            let gap_len = plan.group_start.saturating_sub(frame_cursor);
            if gap_len > 0 {
                for slot in &mut positions[frame_cursor..plan.group_start] {
                    *slot = [pos, pos, pos, 0];
                    pos += 1;
                }
                pos += 1;
            }
            let base = pos;
            let halo = base.saturating_sub(1);
            let (oh, ow) = plan.overview_grid;
            let (sh, sw) = plan.slice_grid;
            let has_slices = !plan.slices.is_empty();
            let canvas_h = if has_slices {
                plan.rows * sh
            } else {
                oh.max(1)
            };
            let canvas_w = if has_slices {
                plan.cols * sw
            } else {
                ow.max(1)
            };
            for slot in &mut positions[plan.group_start..plan.group_end] {
                *slot = [base, base, base, 0];
            }
            positions[plan.group_start] = [base, halo, halo, 0];
            let thumb_start = plan.group_start + 1;
            let h_coords: Vec<usize> = if has_slices && canvas_h > 0 && canvas_w > 0 {
                (0..oh).map(|row| stretch(row, oh, canvas_h)).collect()
            } else {
                (0..oh).collect()
            };
            let w_coords: Vec<usize> = if has_slices && canvas_h > 0 && canvas_w > 0 {
                (0..ow).map(|col| stretch(col, ow, canvas_w)).collect()
            } else {
                (0..ow).collect()
            };
            for row in 0..oh {
                for col in 0..ow {
                    positions[thumb_start + row * ow + col] =
                        [base, base + h_coords[row], base + w_coords[col], 0];
                }
            }
            let image_end = thumb_start + oh * ow;
            positions[image_end] = [base, base + canvas_h, base + canvas_w, 0];
            for (slice_index, range) in plan.slices.iter().enumerate() {
                let cols = plan.cols.max(1);
                let rows = plan.rows.max(1);
                let grid_row = slice_index / cols;
                let grid_col = slice_index % cols;
                let h_off = grid_row * sh;
                let w_off = grid_col * sw;
                positions[range.start - 1] = [base, base + h_off, base + w_off, 0];
                for row in 0..sh {
                    for col in 0..sw {
                        positions[range.start + row * sw + col] =
                            [base, base + h_off + row, base + w_off + col, 0];
                    }
                }
                positions[range.end] = [
                    base,
                    base + h_off + sh.saturating_sub(1),
                    base + w_off + sw.saturating_sub(1),
                    0,
                ];
                if grid_col + 1 == cols && grid_row + 1 < rows && range.end + 1 < ids.len() {
                    positions[range.end + 1] =
                        [base, base + (grid_row + 1) * sh - 1, base + cols * sw, 0];
                }
            }
            pos = base + canvas_h.max(canvas_w) + 1;
            frame_cursor = plan.group_end;
        }
        cursor = plans[end - 1].group_end;
        index = end;
    }
    while cursor < positions.len() {
        positions[cursor] = [pos, pos, pos, 0];
        pos += 1;
        cursor += 1;
    }
    positions
}

fn audio_slots(ids: &[u32]) -> Result<Vec<Range<usize>>, String> {
    let mut slots = Vec::new();
    let mut index = 0usize;
    while index < ids.len() {
        if ids[index] != AUDIO_START {
            index += 1;
            continue;
        }
        let start = index + 1;
        let mut end = start;
        while end < ids.len() && ids[end] == AUDIO_PAD {
            end += 1;
        }
        if end == start || ids.get(end).copied() != Some(AUDIO_END) {
            return Err("MiniCPM-o 5.5 audio slot needs <|audio_start|>...<|audio_end|>".into());
        }
        slots.push(start..end);
        index = end + 1;
    }
    Ok(slots)
}

fn rgb_pixels(image: &image::RgbImage, mean: &[f32; 3], std: &[f32; 3]) -> Vec<f32> {
    image
        .pixels()
        .flat_map(|pixel| {
            (0..3)
                .map(move |channel| (pixel[channel] as f32 / 255.0 - mean[channel]) / std[channel])
        })
        .collect()
}

fn resize(image: &image::DynamicImage, size: ImageSize) -> image::RgbImage {
    image
        .resize_exact(
            size.width as u32,
            size.height as u32,
            image::imageops::FilterType::CatmullRom,
        )
        .to_rgb8()
}

pub(super) fn encode_frame(
    vision: &dyn TensorSource,
    frame: &image::RgbImage,
    pool: &Arc<crate::ComputePool>,
) -> Result<(usize, usize, Vec<f32>), String> {
    let grid = slice_grid(
        ImageSize {
            width: frame.width() as usize,
            height: frame.height() as usize,
        },
        448,
        SLICE_ALIGN,
        1,
    );
    check_grid(&grid)?;
    let size = grid.overview_size;
    let tile = image::imageops::resize(
        frame,
        size.width as u32,
        size.height as u32,
        image::imageops::FilterType::CatmullRom,
    );
    let weights = MiniCpmV47Weights::load(vision)?;
    let mut scratch = MiniCpmV47Scratch::default();
    let nx = size.width / PATCH;
    let ny = size.height / PATCH;
    let pixels = rgb_pixels(&tile, &weights.config.image_mean, &weights.config.image_std);
    let encoded = encode_tile(&weights, &mut scratch, pool, &pixels, nx, ny)?;
    let rows = ny / MERGE;
    let cols = nx / MERGE;
    if encoded.len() != rows * cols * WIDTH {
        return Err("MiniCPM-o 5.5 frame vision width mismatch".into());
    }
    Ok((rows, cols, encoded))
}

pub(super) fn canvas_frame_positions(base: usize, rows: usize, cols: usize) -> Vec<[usize; 4]> {
    let halo = base.saturating_sub(1);
    let mut positions = Vec::with_capacity(rows * cols + 2);
    positions.push([base, halo, halo, 0]);
    for row in 0..rows {
        for col in 0..cols {
            positions.push([base, base + row, base + col, 0]);
        }
    }
    positions.push([base, base + rows, base + cols, 0]);
    positions
}

pub(super) fn prompt_length(
    tokenizer: &BPETokenizer,
    prompt: &[u32],
    images: &[image::DynamicImage],
    budget: usize,
) -> Result<usize, String> {
    Ok(layout_images(tokenizer, prompt, images, budget)?.0.len())
}

#[derive(Clone)]
pub(crate) struct Runtime {
    model: Arc<Mutex<Qwen35Model<'static>>>,
    _source: Arc<dyn TensorSource>,
    tokenizer: Arc<BPETokenizer>,
    pool: Arc<crate::ComputePool>,
    prefill_batch_size: usize,
    max_context: usize,
    compute: ComputePolicy,
    kv_format: KvFormat,
    mmproj: Option<Arc<dyn TensorSource>>,
    audio_mmproj: Option<Arc<dyn TensorSource>>,
    resident: Arc<DecoderCache>,
}

impl Runtime {
    pub(crate) fn new(options: RuntimeOptions) -> Result<Self, String> {
        options.compute.check_build()?;
        let source = options.source.clone();
        super::validate(
            source.as_ref(),
            &options.tokenizer,
            options.mmproj.as_deref(),
        )?;
        if let Some(audio) = options.audio_mmproj.as_deref() {
            let width = audio::width(audio)?;
            if width != WIDTH {
                return Err(format!(
                    "MiniCPM-o 5.5 audio projector width must be {WIDTH}, got {width}"
                ));
            }
        }
        let _scope = options.compute.enter_legacy_scope();
        let mut model = Qwen35Model::from_source(source.as_ref())?;
        model.config.use_native_moe_arithmetic();
        model.interleaved_mrope = true;
        // SAFETY: `_source` is owned by this runtime and outlives the model.
        let model: Qwen35Model<'static> = unsafe { std::mem::transmute(model) };
        let runtime = Self {
            model: Arc::new(Mutex::new(model)),
            _source: source,
            tokenizer: options.tokenizer,
            pool: options.pool,
            prefill_batch_size: options.prefill_batch_size,
            max_context: options.max_context,
            compute: options.compute,
            kv_format: options.kv_format,
            mmproj: options.mmproj,
            audio_mmproj: options.audio_mmproj,
            resident: Arc::new(DecoderCache::with_max_idle_capacity(
                options.max_context.max(1).min(8192),
            )),
        };
        if runtime.compute == ComputePolicy::Vulkan {
            let capacity = runtime.context_capacity();
            let mut model = runtime.model.lock().map_err(|e| e.to_string())?;
            let _lease = runtime.lease_session(&mut model, capacity)?;
        }
        Ok(runtime)
    }

    fn context_capacity(&self) -> usize {
        self.model
            .lock()
            .map(|model| self.max_context.min(model.config.n_ctx).max(1))
            .unwrap_or(1)
    }

    fn lease_session<'a>(
        &'a self,
        model: &'a mut Qwen35Model<'static>,
        capacity: usize,
    ) -> Result<Lease<'a, 'static, Qwen35Model<'static>>, String> {
        let mut lease = self.resident.lease(
            model,
            &self._source,
            capacity,
            self.prefill_batch_size,
            self.pool.clone(),
            self.compute,
            self.kv_format,
            Output::Logits,
        )?;
        lease.use_device_state_only()?;
        Ok(lease)
    }

    fn images(&self, bytes: &[Vec<u8>]) -> Result<Vec<image::DynamicImage>, String> {
        if !bytes.is_empty() && self.mmproj.is_none() {
            return Err("MiniCPM-o images require --mmproj".into());
        }
        bytes
            .iter()
            .map(|bytes| crate::app::media::decode_image_bytes(bytes))
            .collect()
    }

    fn prepare(
        &self,
        model: &Qwen35Model<'static>,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Prefill, String> {
        let capacity = self.max_context.min(model.config.n_ctx).max(1);
        if audio.is_empty() && request.images.is_empty() && request.video.is_none() {
            super::verify_images_for(&request.token_ids, 0, IMAGE)?;
            if request.token_ids.contains(&AUDIO_MARKER) {
                return Err("MiniCPM-o requires one <|audio|> per clip".into());
            }
            if request.token_ids.len() > capacity {
                return Err("MiniCPM-o prompt exceeds context budget".into());
            }
            let positions = (0..request.token_ids.len())
                .map(|position| [position, position, position, 0])
                .collect();
            return Ok(Prefill {
                embeddings: model.embed_tokens(&request.token_ids)?,
                tokens: request.token_ids.clone(),
                positions,
            });
        }
        let projectors = Projectors55 {
            llm: model,
            vision: self.mmproj.as_deref(),
            audio: self.audio_mmproj.as_deref(),
            tokenizer: &self.tokenizer,
            pool: &self.pool,
        };
        projectors.prepare(
            request.token_ids.clone(),
            audio,
            &self.images(&request.images)?,
            request.video.as_ref().map(|video| video.frames.as_slice()),
            capacity.saturating_sub(request.max_new_tokens),
        )
    }

    fn validate_request_inner(
        &self,
        ids: &[u32],
        images: &[Vec<u8>],
        max: usize,
    ) -> Result<(), String> {
        if images.is_empty() {
            super::verify_images_for(ids, 0, IMAGE)?;
            if ids.len().saturating_add(max) > self.context_capacity() {
                return Err("MiniCPM-o prompt plus output budget exceeds context".into());
            }
            return Ok(());
        }
        let decoded = self.images(images)?;
        let len = prompt_length(
            &self.tokenizer,
            ids,
            &decoded,
            self.context_capacity().saturating_sub(max),
        )?;
        if len.saturating_add(max) > self.context_capacity() {
            return Err("MiniCPM-o prompt plus output budget exceeds context".into());
        }
        Ok(())
    }

    fn generate_with_audio(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        let _scope = self.compute.enter_legacy_scope();
        let capacity = self.context_capacity();
        let mut model = self.model.lock().map_err(|e| e.to_string())?;
        let input = self.prepare(&model, request, audio)?;
        let mut session = self.lease_session(&mut model, capacity)?;
        let mut logits = session.step(&input.embeddings, input.tokens.len(), &input.positions)?;
        let next_position = input
            .positions
            .iter()
            .flat_map(|position| &position[..3])
            .max()
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        let eos = self.tokenizer.eos_id();
        let im_end = self.tokenizer.token_id("<|im_end|>");
        let tts_eos = self.tokenizer.token_id("<|tts_eos|>");
        let endoftext = self.tokenizer.token_id("<|endoftext|>");
        let mut decoder = self.tokenizer.streaming_decoder(false);
        let mut text = String::new();
        let mut token_ids = Vec::new();
        let mut finish = Finish::Limit;
        let mut counts = std::collections::HashMap::new();
        for step in 0..request.max_new_tokens {
            let mut scores = std::mem::take(&mut logits);
            if request.sampling.repetition_penalty != 1.0 && !counts.is_empty() {
                apply_repetition_penalty(&mut scores, &counts, request.sampling.repetition_penalty);
            }
            let token = sample_greedy_or_temperature(&scores, request.sampling.temperature)?;
            if Some(token) == eos
                || Some(token) == im_end
                || Some(token) == tts_eos
                || Some(token) == endoftext
            {
                finish = Finish::Eos;
                break;
            }
            token_ids.push(token);
            if request.sampling.repetition_penalty != 1.0 {
                *counts.entry(token).or_insert(0) += 1;
            }
            let delta = decoder.push(token);
            if !delta.is_empty() {
                text.push_str(&delta);
                if sink.push_text(&delta) == Flow::Stop {
                    finish = Finish::Cancelled;
                    break;
                }
            }
            if step + 1 < request.max_new_tokens {
                let position = next_position + step;
                logits =
                    session.step_with_tokens(&[token], &[[position, position, position, 0]])?;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() {
            text.push_str(&tail);
            if sink.push_text(&tail) == Flow::Stop {
                finish = Finish::Cancelled;
            }
        }
        // The same submit breakdown the other device paths print: where the
        // submission wall-clock goes, so a slow device run can be attributed
        // to the queue submit, the fence wait or the command-buffer reset.
        #[cfg(feature = "vulkan")]
        crate::vulkan::dump_submit_trace();
        Ok(GeneratedText {
            text,
            token_ids,
            finish,
        })
    }

    fn check_video(&self, request: &GenerationRequest, prompt_len: usize) -> Result<(), String> {
        if self.mmproj.is_none() {
            return Err("video input requires --mmproj with the vision component".into());
        }
        if !request.images.is_empty() {
            return Err("MiniCPM-o requires either frames or still images".into());
        }
        let video = request.video.as_ref().ok_or("missing video input")?;
        if !(1..=8).contains(&video.frames.len()) {
            return Err("MiniCPM-o video frames exceed the prompt budget".into());
        }
        let extra: usize = video
            .frames
            .iter()
            .enumerate()
            .map(|(index, frame)| {
                let grid = slice_grid(
                    ImageSize {
                        width: frame.width() as usize,
                        height: frame.height() as usize,
                    },
                    448,
                    SLICE_ALIGN,
                    1,
                );
                let mut id = vec![IMAGE_ID];
                id.extend(
                    self.tokenizer
                        .encode(&index.to_string(), Default::default()),
                );
                id.push(IMAGE_ID + 1);
                2 + id.len() + tile_tokens(grid.overview_size)
            })
            .sum();
        if prompt_len
            .saturating_add(extra)
            .saturating_add(request.max_new_tokens)
            > self.context_capacity()
        {
            return Err("MiniCPM-o video frames exceed the prompt budget".into());
        }
        Ok(())
    }
}

struct Projectors55<'a, 'm> {
    llm: &'a Qwen35Model<'m>,
    vision: Option<&'a dyn TensorSource>,
    audio: Option<&'a dyn TensorSource>,
    tokenizer: &'a BPETokenizer,
    pool: &'a Arc<crate::ComputePool>,
}

pub(super) fn prepare(
    llm: &Qwen35Model<'_>,
    tokenizer: &BPETokenizer,
    vision: Option<&dyn TensorSource>,
    audio: Option<&dyn TensorSource>,
    pool: &Arc<crate::ComputePool>,
    ids: Vec<u32>,
    clips: &[Vec<f32>],
    images: &[image::DynamicImage],
    frames: Option<&[image::RgbImage]>,
    budget: usize,
) -> Result<Prefill, String> {
    Projectors55 {
        llm,
        vision,
        audio,
        tokenizer,
        pool,
    }
    .prepare(ids, clips, images, frames, budget)
}

impl<'a, 'm> Projectors55<'a, 'm> {
    fn prepare(
        &self,
        mut ids: Vec<u32>,
        clips: &[Vec<f32>],
        images: &[image::DynamicImage],
        frames: Option<&[image::RgbImage]>,
        budget: usize,
    ) -> Result<Prefill, String> {
        if frames.is_some() && !images.is_empty() {
            return Err("MiniCPM-o requires either frames or still images".into());
        }
        if !clips.is_empty() {
            ids = audio::expand_with(
                &ids,
                clips,
                budget,
                AUDIO_MARKER,
                AUDIO_START,
                AUDIO_PAD,
                AUDIO_END,
            )?;
        }
        if ids.len() > budget {
            return Err("MiniCPM-o prompt exceeds context budget".into());
        }
        let (ids, plans) = if let Some(frames) = frames {
            layout_frames(self.tokenizer, &ids, frames, budget)?
        } else if !images.is_empty() {
            layout_images(self.tokenizer, &ids, images, budget)?
        } else {
            super::verify_images_for(&ids, 0, IMAGE)?;
            (ids, Vec::new())
        };
        if ids.len() > budget {
            return Err("MiniCPM-o prompt exceeds context budget".into());
        }
        let positions = if plans.is_empty() {
            (0..ids.len())
                .map(|position| [position, position, position, 0])
                .collect()
        } else {
            canvas_positions(&ids, &plans)
        };
        let mut embeddings = self.llm.embed_tokens(&ids)?;

        if !images.is_empty() && frames.is_none() {
            let vision = self
                .vision
                .ok_or("Missing MiniCPM-o 5.5 vision projector")?;
            let weights = MiniCpmV47Weights::load(vision)?;
            let mut scratch = MiniCpmV47Scratch::default();
            for (image, plan) in images.iter().zip(&plans) {
                let grid = slice_grid(
                    ImageSize {
                        width: image.width() as usize,
                        height: image.height() as usize,
                    },
                    448,
                    SLICE_ALIGN,
                    MAX_SLICES,
                );
                let refined = grid.has_slices().then(|| resize(image, grid.refined_size));
                for tile in &plan.tiles {
                    let tile_image = if let Some(crop) = tile.crop {
                        image::imageops::crop_imm(
                            refined.as_ref().unwrap(),
                            crop.x as u32,
                            crop.y as u32,
                            crop.width as u32,
                            crop.height as u32,
                        )
                        .to_image()
                    } else {
                        resize(image, tile.size)
                    };
                    let nx = tile_image.width() as usize / PATCH;
                    let ny = tile_image.height() as usize / PATCH;
                    let pixels = rgb_pixels(
                        &tile_image,
                        &weights.config.image_mean,
                        &weights.config.image_std,
                    );
                    let encoded = encode_tile(&weights, &mut scratch, self.pool, &pixels, nx, ny)?;
                    if encoded.len() != tile.range.len() * WIDTH {
                        return Err("MiniCPM-o 5.5 vision width mismatch".into());
                    }
                    embeddings[tile.range.start * WIDTH..tile.range.end * WIDTH]
                        .copy_from_slice(&encoded);
                }
            }
        } else if let Some(frames) = frames {
            let vision = self
                .vision
                .ok_or("Missing MiniCPM-o 5.5 vision projector")?;
            let weights = MiniCpmV47Weights::load(vision)?;
            let mut scratch = MiniCpmV47Scratch::default();
            for (frame, plan) in frames.iter().zip(&plans) {
                let tile = &plan.tiles[0];
                let tile_image = image::imageops::resize(
                    frame,
                    tile.size.width as u32,
                    tile.size.height as u32,
                    image::imageops::FilterType::CatmullRom,
                );
                let nx = tile_image.width() as usize / PATCH;
                let ny = tile_image.height() as usize / PATCH;
                let pixels = rgb_pixels(
                    &tile_image,
                    &weights.config.image_mean,
                    &weights.config.image_std,
                );
                let encoded = encode_tile(&weights, &mut scratch, self.pool, &pixels, nx, ny)?;
                if encoded.len() != tile.range.len() * WIDTH {
                    return Err("MiniCPM-o 5.5 vision width mismatch".into());
                }
                embeddings[tile.range.start * WIDTH..tile.range.end * WIDTH]
                    .copy_from_slice(&encoded);
            }
        }

        let slots = audio_slots(&ids)?;
        if clips.is_empty() {
            if !slots.is_empty() || ids.contains(&AUDIO_MARKER) {
                return Err("MiniCPM-o requires one <|audio|> per clip".into());
            }
        } else {
            if slots.len() != clips.len() {
                return Err(format!(
                    "MiniCPM-o expected {} audio attachments, found {} slots",
                    clips.len(),
                    slots.len()
                ));
            }
            let audio = self
                .audio
                .ok_or("MiniCPM-o audio prompts require --audio-mmproj")?;
            let width = audio::width(audio)?;
            if width != WIDTH {
                return Err("MiniCPM-o 5.5 audio projector width mismatch".into());
            }
            for (clip, range) in clips.iter().zip(&slots) {
                let features = audio::encode_with_width(audio, self.pool, clip, width)?;
                if features.len() != range.len() * WIDTH {
                    return Err("MiniCPM-o 5.5 audio length mismatch".into());
                }
                embeddings[range.start * WIDTH..range.end * WIDTH].copy_from_slice(&features);
            }
        }
        Ok(Prefill {
            tokens: ids,
            embeddings,
            positions,
        })
    }
}

impl TextRuntime for Runtime {
    fn arch(&self) -> &str {
        "qwen35moe"
    }

    fn context_length(&self) -> usize {
        self.context_capacity()
    }

    fn validate_request(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<(), String> {
        self.validate_request_inner(token_ids, images, max_new_tokens)
    }

    fn preflight_prompt(
        &self,
        token_ids: &[u32],
        images: &[Vec<u8>],
        max_new_tokens: usize,
    ) -> Result<Option<usize>, String> {
        if images.is_empty() {
            super::verify_images_for(token_ids, 0, IMAGE)?;
            if token_ids.len().saturating_add(max_new_tokens) > self.context_capacity() {
                return Err("MiniCPM-o prompt plus output budget exceeds context".into());
            }
            return Ok(None);
        }
        let decoded = self.images(images)?;
        let len = prompt_length(
            &self.tokenizer,
            token_ids,
            &decoded,
            self.context_capacity().saturating_sub(max_new_tokens),
        )?;
        Ok(Some(len))
    }

    fn validate_video_request(&self, request: &GenerationRequest) -> Result<(), String> {
        super::verify_images_for(&request.token_ids, 0, IMAGE)?;
        self.check_video(request, request.token_ids.len())
    }

    fn validate_audio_capability(&self) -> Result<(), String> {
        audio::validate(
            self.audio_mmproj
                .as_deref()
                .ok_or("MiniCPM-o requires --audio-mmproj")?,
        )
    }

    fn fork_audio_scorer(&self) -> Option<Box<dyn TextRuntime>> {
        self.audio_mmproj.as_ref()?;
        Some(Box::new(self.clone()))
    }

    fn validate_audio_request(
        &self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<(), String> {
        self.validate_audio_capability()?;
        let ids = audio::expand_with(
            &request.token_ids,
            audio,
            self.context_capacity()
                .saturating_sub(request.max_new_tokens),
            AUDIO_MARKER,
            AUDIO_START,
            AUDIO_PAD,
            AUDIO_END,
        )?;
        if request.video.is_some() {
            super::verify_images_for(&ids, 0, IMAGE)?;
            return self.check_video(request, ids.len());
        }
        self.validate_request_inner(&ids, &request.images, request.max_new_tokens)
    }

    fn generate(
        &mut self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.generate_with_audio(request, &[], sink)
    }

    fn generate_audio(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
        sink: &mut dyn TokenSink,
    ) -> Result<GeneratedText, String> {
        self.generate_with_audio(request, audio, sink)
    }

    fn logits(&mut self, request: &GenerationRequest) -> Result<Vec<f32>, String> {
        self.audio_request_logits(request, &[])
    }

    fn audio_logits(&mut self, ids: &[u32], audio: &[Vec<f32>]) -> Result<Vec<f32>, String> {
        self.audio_request_logits(&GenerationRequest::new(ids.to_vec(), 1), audio)
    }

    fn audio_request_logits(
        &mut self,
        request: &GenerationRequest,
        audio: &[Vec<f32>],
    ) -> Result<Vec<f32>, String> {
        let _scope = self.compute.enter_legacy_scope();
        let capacity = self.context_capacity();
        let mut model = self.model.lock().map_err(|e| e.to_string())?;
        let input = self.prepare(&model, request, audio)?;
        let mut session = self.lease_session(&mut model, capacity)?;
        session.step(&input.embeddings, input.tokens.len(), &input.positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, MetaValueType};
    use std::collections::HashMap;

    fn tiny_tokenizer() -> BPETokenizer {
        let tokens = [
            "<unk>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "u", "s", "e", "r", "\n",
        ];
        let types = [1u32; 16];
        let metadata: HashMap<String, MetaValue> = HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetaValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                MetaValue::String("qwen2".into()),
            ),
            (
                "tokenizer.ggml.tokens".into(),
                MetaValue::Array(
                    MetaValueType::String,
                    tokens
                        .iter()
                        .map(|token| MetaValue::String((*token).into()))
                        .collect(),
                ),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetaValue::Array(
                    MetaValueType::Uint32,
                    types.iter().copied().map(MetaValue::Uint32).collect(),
                ),
            ),
            (
                "tokenizer.ggml.merges".into(),
                MetaValue::Array(MetaValueType::String, Vec::new()),
            ),
        ]);
        BPETokenizer::from_gguf_metadata(|key| metadata.get(key).cloned()).unwrap()
    }

    #[test]
    fn images_get_official_image_ids() {
        let tokenizer = tiny_tokenizer();
        let image = image::DynamicImage::new_rgb8(448, 448);
        let (ids, plans) = layout_images(&tokenizer, &[IMAGE, 9], &[image], 4096).unwrap();
        assert_eq!(&ids[..4], &[IMAGE_ID, 1, IMAGE_ID + 1, IMAGE]);
        assert_eq!(plans[0].group_start, 3);
        assert_eq!(plans[0].group_end, 3 + 2 + 64);
        assert_eq!(ids.last(), Some(&9));
    }

    #[test]
    fn video_frames_get_per_frame_image_ids_and_stay_separate() {
        let tokenizer = tiny_tokenizer();
        let mut prompt = vec![IM_START];
        prompt.extend(tokenizer.encode("user\n", Default::default()));
        prompt.push(9);
        let at = prompt.len() - 1;
        let frames = [
            image::RgbImage::new(448, 448),
            image::RgbImage::new(448, 448),
        ];
        let (ids, plans) = layout_frames(&tokenizer, &prompt, &frames, 4096).unwrap();
        assert_eq!(&ids[at..at + 4], &[IMAGE_ID, 1, IMAGE_ID + 1, IMAGE]);
        assert_eq!(plans[1].group_start, plans[0].group_end + 3);
        let positions = canvas_positions(&ids, &plans);
        let first_base = at + 3;
        assert_eq!(
            positions[plans[0].group_start],
            [first_base, first_base - 1, first_base - 1, 0]
        );
        let span = plans[0].overview_grid.0.max(plans[0].overview_grid.1);
        assert_eq!(
            positions[plans[1].group_start][0],
            first_base + span + 1 + 3
        );
    }

    #[test]
    fn audio_slots_require_start_pad_end() {
        let ids = [AUDIO_START, AUDIO_PAD, AUDIO_PAD, AUDIO_END, 7];
        assert_eq!(audio_slots(&ids).unwrap(), [1..3]);
        assert!(audio_slots(&[AUDIO_START, AUDIO_PAD, 7]).is_err());
        assert!(audio_slots(&[AUDIO_START, AUDIO_END]).is_err());
    }

    #[test]
    fn single_frame_canvas_positions_match_the_group_layout() {
        let ids = [IMAGE, UNK, UNK, IMAGE_END];
        let plan = ImagePlan {
            group_start: 0,
            group_end: 4,
            overview_grid: (1, 2),
            slice_grid: (0, 0),
            rows: 0,
            cols: 0,
            slices: Vec::new(),
            tiles: Vec::new(),
        };
        let positions = canvas_positions(&ids, std::slice::from_ref(&plan));
        assert_eq!(positions, canvas_frame_positions(0, 1, 2));
        assert_eq!(positions[0], [0, 0, 0, 0]);
        assert_eq!(positions[2], [0, 0, 1, 0]);
        assert_eq!(positions[3], [0, 1, 2, 0]);
    }

    #[test]
    fn sliced_canvas_stretches_the_thumbnail_and_advances_the_cursor() {
        assert_eq!(stretch(0, 2, 4), 0);
        assert_eq!(stretch(1, 2, 4), 3);
        assert_eq!(stretch(0, 1, 4), 0);
        let ids = [IMAGE, UNK, IMAGE_END];
        let plan = ImagePlan {
            group_start: 0,
            group_end: 3,
            overview_grid: (1, 1),
            slice_grid: (1, 1),
            rows: 2,
            cols: 2,
            slices: Vec::new(),
            tiles: Vec::new(),
        };
        let positions = canvas_positions(&ids, std::slice::from_ref(&plan));
        assert_eq!(positions[2], [0, 1, 1, 0]);
    }

    #[test]
    #[ignore = "requires the pinned 5.5 Q4_K_M language GGUF"]
    fn prompt_and_greedy_match_official_v55() {
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        use crate::ops::sampling::sample_greedy_or_temperature;
        let path = std::env::var_os("MINICPMO_LLM").unwrap();
        let source: Arc<dyn TensorSource> =
            Arc::from(open_model_source(std::path::Path::new(&path), ComponentRole::Llm).unwrap());
        let tokenizer =
            BPETokenizer::from_gguf_metadata(|key| source.metadata(key).cloned()).unwrap();
        let template =
            crate::prompt::jinja::template_from_source(&|key| source.metadata(key).cloned())
                .unwrap()
                .unwrap();
        let text = "List the first five prime numbers separated by commas. No other text.";
        let ids = crate::models::minicpmo::prompt::single_turn(
            &tokenizer,
            &template,
            None,
            text,
            Some(false),
        )
        .unwrap();
        // Official tokenizer.json + chat_template.jinja with add_generation_prompt.
        assert_eq!(
            ids,
            [
                248045, 846, 198, 826, 279, 1118, 4097, 9944, 4947, 18101, 539, 73982, 13, 2233,
                975, 1414, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
            ]
        );
        let mut model = Qwen35Model::from_source(source.as_ref()).unwrap();
        model.config.use_native_moe_arithmetic();
        model.interleaved_mrope = true;
        let embeddings = model.embed_tokens(&ids).unwrap();
        let positions: Vec<[usize; 4]> = (0..ids.len()).map(|i| [i, i, i, 0]).collect();
        let pool = Arc::new(crate::ComputePool::new(8));
        let mut session =
            Qwen35Session::new_with_compute(&mut model, 512, 32, pool, ComputePolicy::Cpu).unwrap();
        let mut logits = session.step(&embeddings, ids.len(), &positions).unwrap();
        let mut next = ids.len();
        let mut out = Vec::new();
        for _ in 0..16 {
            let token = sample_greedy_or_temperature(&mut logits, 0.0).unwrap();
            if matches!(token, 248046 | 248044) {
                break;
            }
            out.push(token);
            logits = session
                .step_with_tokens(&[token], &[[next, next, next, 0]])
                .unwrap();
            next += 1;
        }
        eprintln!("v55 greedy={out:?}");
        assert_eq!(out, tokenizer.encode("2, 3, 5, 7, 11", Default::default()));
    }

    #[test]
    #[ignore = "requires MINICPMO_VISION, MINICPMO_IMAGE and MINICPMO_VISION_ORACLE"]
    fn vision_frame_matches_oracle_v55() {
        use crate::format::ggufrs::{open_model_source, ComponentRole};
        let vision_path = std::env::var_os("MINICPMO_VISION").unwrap();
        let vision =
            open_model_source(std::path::Path::new(&vision_path), ComponentRole::Mmproj).unwrap();
        let image = image::open(std::env::var_os("MINICPMO_IMAGE").unwrap())
            .unwrap()
            .to_rgb8();
        let pool = Arc::new(crate::ComputePool::new(8));
        let (rows, cols, got) = encode_frame(vision.as_ref(), &image, &pool).unwrap();
        let bytes = std::fs::read(std::env::var_os("MINICPMO_VISION_ORACLE").unwrap()).unwrap();
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let oracle: Vec<f32> = bytes[4..4 + n * 4]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        assert_eq!(oracle.len(), rows * cols * WIDTH);
        let mut max_abs = 0f32;
        let mut num = 0f64;
        let mut den = 0f64;
        let mut dot = 0f64;
        let mut na = 0f64;
        let mut nb = 0f64;
        for (a, b) in got.iter().zip(&oracle) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            num += (d as f64) * (d as f64);
            den += (*b as f64) * (*b as f64);
            dot += (*a as f64) * (*b as f64);
            na += (*a as f64) * (*a as f64);
            nb += (*b as f64) * (*b as f64);
        }
        let rel_l2 = (num / den.max(1e-30)).sqrt();
        let cos = dot / ((na.sqrt() * nb.sqrt()).max(1e-30));
        eprintln!(
            "v55 vision rows={rows} cols={cols} max_abs={max_abs:.6} rel_l2={rel_l2:.6} cos={cos:.7}"
        );
        assert!(rel_l2 < 0.05, "vision rel_l2 {rel_l2}");
        assert!(cos > 0.999, "vision cos {cos}");
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn image_logits(
    source: &dyn TensorSource,
    vision: &dyn TensorSource,
    image: image::DynamicImage,
    prompt: &str,
    system: Option<&str>,
    threads: usize,
    batch: usize,
    max_context: usize,
) -> Result<(Vec<f32>, std::time::Duration), String> {
    let tokenizer = Arc::new(BPETokenizer::from_gguf_metadata(|key| {
        source.metadata(key).cloned()
    })?);
    super::validate(source, &tokenizer, Some(vision))?;
    let template = crate::prompt::jinja::template_from_source(&|key| source.metadata(key).cloned())
        .ok_or("missing MiniCPM-o template")??;
    let ids = super::prompt::single_turn(&tokenizer, &template, system, prompt, None)?;
    let mut model = Qwen35Model::from_source(source)?;
    model.config.use_native_moe_arithmetic();
    model.interleaved_mrope = true;
    let pool = Arc::new(crate::ComputePool::new(threads));
    let projectors = Projectors55 {
        llm: &model,
        vision: Some(vision),
        audio: None,
        tokenizer: &tokenizer,
        pool: &pool,
    };
    let prepared = projectors.prepare(
        ids,
        &[],
        &[image],
        None,
        max_context.min(model.config.n_ctx),
    )?;
    let mut session = Qwen35Session::new_with_compute(
        &mut model,
        prepared.tokens.len(),
        batch,
        pool,
        ComputePolicy::legacy(),
    )?;
    let start = std::time::Instant::now();
    let logits = session.step(
        &prepared.embeddings,
        prepared.tokens.len(),
        &prepared.positions,
    )?;
    Ok((logits, start.elapsed()))
}
