//! Qwen2.5 ViT and the Bailing image-to-text projection for reference images.

use super::{text::project, trace};
use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::diffusion::common::require_finite;
use crate::models::gemma4::vision::resize_bicubic_pillow;
use crate::ops::kernel::{PreparedRows, QuantizedTensor, Weight};
use crate::ops::nn::{load_float_values, rms_norm_rows, Linear};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::{
    attention_value_reduce, bf16_round_inplace, bf16_to_f32, dot_f32, f32_to_bf16,
    gelu_erf_inplace, silu_inplace, softmax_inplace, sum_sq_f32, vec_add_into, vec_mul_inplace,
};
use image::DynamicImage;

const PATCH: usize = 14;
const MERGE: usize = 2;
const FACTOR: usize = PATCH * MERGE;
const MERGE_AREA: usize = MERGE * MERGE;
const CHANNELS: usize = 3;
const FRAMES_PER_PATCH: usize = 2;
const PATCH_WIDTH: usize = CHANNELS * FRAMES_PER_PATCH * PATCH * PATCH;
pub(super) const WINDOW_SIZE: usize = 112;
const WINDOW_GROUPS: usize = WINDOW_SIZE / FACTOR;
const IMAGE_PIXELS: usize = 451_584;
const HIDDEN: usize = 1280;
const HEADS: usize = 16;
const HEAD_DIM: usize = HIDDEN / HEADS;
const QKV_WIDTH: usize = 3 * HIDDEN;
const FFN: usize = 3456;
const DEPTH: usize = 32;
const MERGER_WIDTH: usize = MERGE_AREA * HIDDEN;
const MERGER_OUTPUT: usize = 8192;
const OUTPUT: usize = 2048;
const EPS: f32 = 1e-6;

pub(super) struct Vision<'a> {
    patch: Linear<'a>,
    blocks: Vec<Block<'a>>,
    merge_norm: Vec<f32>,
    merge_in: Linear<'a>,
    merge_out: Linear<'a>,
    proj_in: Linear<'a>,
    proj_out: Linear<'a>,
}

impl<'a> Vision<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let name = "vision.patch_embed.proj.weight";
        let ty = require_tensor_type(
            source,
            name,
            &[PATCH, PATCH, FRAMES_PER_PATCH, CHANNELS, HIDDEN].map(|dim| dim as u64),
            &[GGMLType::BF16, GGMLType::F16, GGMLType::F32],
        )?;
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            source
                .tensor_slice(name)
                .ok_or("Missing vision patch weight")?,
            ty,
            PATCH_WIDTH,
            HIDDEN,
        ));
        Ok(Self {
            patch: Linear::from_weight(weight, None)?,
            blocks: (0..DEPTH)
                .map(|index| Block::load(source, index))
                .collect::<Result<_, _>>()?,
            merge_norm: load_float_values(source, "vision.merger.ln_q.weight", &[HIDDEN as u64])?,
            merge_in: linear(source, "vision.merger.mlp.0", MERGER_WIDTH, MERGER_WIDTH)?,
            merge_out: linear(source, "vision.merger.mlp.2", MERGER_WIDTH, MERGER_OUTPUT)?,
            proj_in: linear(source, "linear_proj.0", MERGER_OUTPUT, OUTPUT)?,
            proj_out: linear(source, "linear_proj.2", OUTPUT, OUTPUT)?,
        })
    }

    pub(super) fn encode(
        &self,
        pool: &ComputePool,
        image: &DynamicImage,
        resize: ReferenceResize,
    ) -> Result<Vec<f32>, String> {
        let Patches {
            values,
            groups,
            window_ends,
            rotary,
        } = prepare_patches(image, resize)?;
        let rows = rotary.len();
        let mut scratch = PreparedRows::new(rows, MERGER_OUTPUT);
        let [mut hidden] = project_bf16(pool, &mut scratch, [&self.patch], &values)?;
        drop(values);

        for (index, block) in self.blocks.iter().enumerate() {
            let windows: &[usize] = if matches!(index, 7 | 15 | 23 | 31) {
                &[0, rows]
            } else {
                &window_ends
            };
            block.forward(pool, &mut scratch, &mut hidden, &rotary, windows)?;
        }

        let normalized = normalize(&hidden, &self.merge_norm)?;
        drop(hidden);
        let [mut merged] = project_bf16(pool, &mut scratch, [&self.merge_in], &normalized)?;
        gelu_erf_inplace(&mut merged);
        bf16_round_inplace(&mut merged);
        let [merged] = project_bf16(pool, &mut scratch, [&self.merge_out], &merged)?;
        let [mut projected] = project_bf16(pool, &mut scratch, [&self.proj_in], &merged)?;
        gelu_erf_inplace(&mut projected);
        bf16_round_inplace(&mut projected);
        let [mut projected] = project_bf16(pool, &mut scratch, [&self.proj_out], &projected)?;

        let mut output = vec![0.0; projected.len()];
        for (row, group) in projected.chunks_exact_mut(OUTPUT).zip(groups) {
            let norm = bf16((sum_sq_f32(row).sqrt() as f32).max(1e-12));
            row.iter_mut().for_each(|value| *value /= norm);
            bf16_round_inplace(row);
            output[group * OUTPUT..(group + 1) * OUTPUT].copy_from_slice(row);
        }
        require_finite(&output, "Ming-Image vision embeddings")?;
        trace("vision_embeddings", &output, &[rows / MERGE_AREA, OUTPUT])?;
        Ok(output)
    }
}

struct Block<'a> {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    qkv: Linear<'a>,
    out: Linear<'a>,
    gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> Block<'a> {
    fn load(source: &'a dyn TensorSource, index: usize) -> Result<Self, String> {
        let prefix = format!("vision.blocks.{index}");
        let norm =
            |name| load_float_values(source, &format!("{prefix}.{name}.weight"), &[HIDDEN as u64]);
        let load = |name, input, output| linear(source, &format!("{prefix}.{name}"), input, output);
        Ok(Self {
            norm1: norm("norm1")?,
            norm2: norm("norm2")?,
            qkv: load("attn.qkv", HIDDEN, QKV_WIDTH)?,
            out: load("attn.proj", HIDDEN, HIDDEN)?,
            gate: load("mlp.gate_proj", HIDDEN, FFN)?,
            up: load("mlp.up_proj", HIDDEN, FFN)?,
            down: load("mlp.down_proj", FFN, HIDDEN)?,
        })
    }

    fn forward(
        &self,
        pool: &ComputePool,
        scratch: &mut PreparedRows,
        hidden: &mut [f32],
        rotary: &[Rope],
        windows: &[usize],
    ) -> Result<(), String> {
        let normalized = normalize(hidden, &self.norm1)?;
        let [mut qkv] = project_bf16(pool, scratch, [&self.qkv], &normalized)?;
        for (row, rope) in qkv.chunks_exact_mut(QKV_WIDTH).zip(rotary) {
            rope.apply(&mut row[..2 * HIDDEN]);
        }
        let attention = eager_attention(pool, &qkv, windows);
        drop(qkv);
        let [update] = project_bf16(pool, scratch, [&self.out], &attention)?;
        vec_add_into(&update, hidden);
        bf16_round_inplace(hidden);

        let normalized = normalize(hidden, &self.norm2)?;
        let [mut gate, mut up] = project_bf16(pool, scratch, [&self.gate, &self.up], &normalized)?;
        silu_inplace(&mut gate);
        bf16_round_inplace(&mut gate);
        vec_mul_inplace(&gate, &mut up);
        bf16_round_inplace(&mut up);
        let [update] = project_bf16(pool, scratch, [&self.down], &up)?;
        vec_add_into(&update, hidden);
        bf16_round_inplace(hidden);
        Ok(())
    }
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Linear<'a>, String> {
    Linear::from_source(
        source,
        &format!("{name}.weight"),
        Some(&format!("{name}.bias")),
        input,
        output,
    )
}

fn normalize(input: &[f32], weight: &[f32]) -> Result<Vec<f32>, String> {
    let mut values = rms_norm_rows(input, input.len() / weight.len(), weight, EPS)?;
    bf16_round_inplace(&mut values);
    Ok(values)
}

fn project_bf16<const N: usize>(
    pool: &ComputePool,
    scratch: &mut PreparedRows,
    layers: [&Linear<'_>; N],
    input: &[f32],
) -> Result<[Vec<f32>; N], String> {
    let mut output = project(pool, scratch, layers, input)?;
    for values in &mut output {
        bf16_round_inplace(values);
    }
    Ok(output)
}

fn bf16(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(value))
}

fn eager_attention(pool: &ComputePool, qkv: &[f32], windows: &[usize]) -> Vec<f32> {
    let rows = qkv.len() / QKV_WIDTH;
    let scale = (HEAD_DIM as f32).sqrt().recip();
    let mut output = vec![0.0; rows * HIDDEN];
    let output_ptr = output.as_mut_ptr();
    let longest_window = windows.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
    pool.compute(|worker, workers| {
        let start = rows * worker / workers;
        let end = rows * (worker + 1) / workers;
        // SAFETY: the pool joins before return and workers write disjoint row ranges.
        let output = unsafe {
            std::slice::from_raw_parts_mut(output_ptr.add(start * HIDDEN), (end - start) * HIDDEN)
        };
        let mut scores = vec![0.0; longest_window];
        let mut window = windows.partition_point(|&end| end <= start);
        for (offset, output_row) in output.chunks_exact_mut(HIDDEN).enumerate() {
            let row = start + offset;
            if row == windows[window] {
                window += 1;
            }
            let visible = &qkv[windows[window - 1] * QKV_WIDTH..windows[window] * QKV_WIDTH];
            let keys = visible.len() / QKV_WIDTH;
            let scores = &mut scores[..keys];
            let query = &qkv[row * QKV_WIDTH..row * QKV_WIDTH + HIDDEN];
            for (head, (query, output_head)) in query
                .chunks_exact(HEAD_DIM)
                .zip(output_row.chunks_exact_mut(HEAD_DIM))
                .enumerate()
            {
                let offset = head * HEAD_DIM;
                let key_start = HIDDEN + offset;
                for (score, key) in scores.iter_mut().zip(visible.chunks_exact(QKV_WIDTH)) {
                    // PyTorch eager materializes BF16 QK before scaling.
                    *score = bf16(
                        bf16(dot_f32(
                            query,
                            &key[key_start..key_start + HEAD_DIM],
                            HEAD_DIM,
                        )) * scale,
                    );
                }
                softmax_inplace(scores);
                bf16_round_inplace(scores);
                attention_value_reduce(
                    visible,
                    scores,
                    output_head,
                    2 * HIDDEN,
                    QKV_WIDTH,
                    offset,
                    keys,
                    HEAD_DIM,
                );
            }
        }
    });
    bf16_round_inplace(&mut output);
    output
}

struct Rope {
    cos: [f32; HEAD_DIM / 2],
    sin: [f32; HEAD_DIM / 2],
}

impl Rope {
    fn apply(&self, qk: &mut [f32]) {
        rope_neox_apply_coefficients(qk, HEAD_DIM, &self.cos, &self.sin);
        bf16_round_inplace(qk);
    }
}

struct Patches {
    values: Vec<f32>,
    groups: Vec<usize>,
    window_ends: Vec<usize>,
    rotary: Vec<Rope>,
}

#[derive(Clone, Copy)]
pub(super) struct ReferenceResize {
    fetched: [usize; 2],
    resized: [usize; 2],
}

impl ReferenceResize {
    pub(super) fn new(image: &DynamicImage) -> Result<Self, String> {
        let shape = [image.height() as usize, image.width() as usize];
        // The edit entry point resizes in fetch_image before calling the model processor.
        let fetched = smart_resize(shape, 4 * FACTOR * FACTOR, 1024 * FACTOR * FACTOR)?;
        let resized = smart_resize(fetched, IMAGE_PIXELS, IMAGE_PIXELS)?;
        Ok(Self { fetched, resized })
    }

    pub(super) fn grid(self) -> [usize; 2] {
        self.resized.map(|dim| dim / FACTOR)
    }
}

fn prepare_patches(image: &DynamicImage, resize: ReferenceResize) -> Result<Patches, String> {
    let mut shape = [image.height() as usize, image.width() as usize];
    let mut pixels = image.to_rgb8().into_raw();
    for target in [resize.fetched, resize.resized] {
        if target != shape {
            pixels = resize_bicubic_pillow(&pixels, shape[1], shape[0], target[1], target[0])?;
            shape = target;
        }
    }
    let grid = resize.grid();
    let group_count = grid[0] * grid[1];
    let patch_count = group_count * MERGE_AREA;
    let mut values = Vec::with_capacity(patch_count * PATCH_WIDTH);
    let mut groups = Vec::with_capacity(group_count);
    let mut window_ends = vec![0];
    let mut rotary = Vec::with_capacity(patch_count);
    let table: [[f32; 256]; CHANNELS] = std::array::from_fn(|c| {
        let mean = [0.48145466, 0.4578275, 0.40821073][c];
        let std = [0.26862954, 0.26130258, 0.27577711][c];
        std::array::from_fn(|byte| bf16((byte as f32 / 255.0 - mean) / std))
    });
    let frequencies: [f32; HEAD_DIM / 4] = std::array::from_fn(|index| {
        10_000.0_f32
            .powf(index as f32 / (HEAD_DIM / 4) as f32)
            .recip()
    });
    for y_window in (0..grid[0]).step_by(WINDOW_GROUPS) {
        for x_window in (0..grid[1]).step_by(WINDOW_GROUPS) {
            for y_group in y_window..(y_window + WINDOW_GROUPS).min(grid[0]) {
                for x_group in x_window..(x_window + WINDOW_GROUPS).min(grid[1]) {
                    groups.push(y_group * grid[1] + x_group);
                    for y in y_group * MERGE..(y_group + 1) * MERGE {
                        for x in x_group * MERGE..(x_group + 1) * MERGE {
                            let mut rope = Rope {
                                cos: [0.0; HEAD_DIM / 2],
                                sin: [0.0; HEAD_DIM / 2],
                            };
                            for (axis, position) in [y, x].into_iter().enumerate() {
                                for (i, freq) in frequencies.iter().enumerate() {
                                    let offset = axis * frequencies.len() + i;
                                    (rope.sin[offset], rope.cos[offset]) =
                                        (position as f32 * freq).sin_cos();
                                }
                            }
                            rotary.push(rope);
                            for (channel, normalized) in table.iter().enumerate() {
                                let start = values.len();
                                for py in y * PATCH..(y + 1) * PATCH {
                                    let pixel = (py * shape[1] + x * PATCH) * CHANNELS;
                                    values.extend(
                                        pixels[pixel..pixel + PATCH * CHANNELS]
                                            .chunks_exact(CHANNELS)
                                            .map(|p| normalized[p[channel] as usize]),
                                    );
                                }
                                // Still images repeat the same frame within each Conv3d patch.
                                values.extend_from_within(start..);
                            }
                        }
                    }
                }
            }
            window_ends.push(groups.len() * MERGE_AREA);
        }
    }
    Ok(Patches {
        values,
        groups,
        window_ends,
        rotary,
    })
}

fn smart_resize(
    shape: [usize; 2],
    min_pixels: usize,
    max_pixels: usize,
) -> Result<[usize; 2], String> {
    let [height, width] = shape;
    if height.min(width) == 0 || height.max(width) as f64 / height.min(width) as f64 > 200.0 {
        return Err(
            "Ming-Image references require positive dimensions and aspect ratio at most 200".into(),
        );
    }
    let factor = FACTOR as f64;
    let mut merged = shape.map(|side| (side as f64 / factor).round_ties_even().max(1.0));
    let rounded_pixels = merged[0] * merged[1] * factor * factor;
    let original_pixels = height as f64 * width as f64;
    if rounded_pixels > max_pixels as f64 {
        let beta = (original_pixels / max_pixels as f64).sqrt();
        merged = shape.map(|side| (side as f64 / beta / factor).floor());
    } else if rounded_pixels < min_pixels as f64 {
        let beta = (min_pixels as f64 / original_pixels).sqrt();
        merged = shape.map(|side| (side as f64 * beta / factor).ceil());
    }
    Ok(merged.map(|side| side as usize * FACTOR))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_resize_matches_both_oracle_stages() {
        let fetched = smart_resize([49, 77], 4 * FACTOR * FACTOR, 1024 * FACTOR * FACTOR).unwrap();
        assert_eq!(fetched, [56, 84]);
        assert_eq!(smart_resize(fetched, 451_584, 451_584).unwrap(), [560, 840]);
        assert_eq!(smart_resize([70, 98], 1, 802_816).unwrap(), [56, 112]);
        assert!(smart_resize([1, 201], 3_136, 802_816).is_err());
    }

    #[test]
    fn vision_patches_match_oracle_in_window_order() {
        let image = image::RgbImage::from_fn(77, 49, |x, y| {
            image::Rgb([
                (x * 17 + y * 3) as u8,
                (x + y * 19) as u8,
                (x * 5 + y * 7) as u8,
            ])
        });
        let image = image.into();
        let resize = ReferenceResize::new(&image).unwrap();
        let patches = prepare_patches(&image, resize).unwrap();
        assert_eq!(resize.grid(), [20, 30]);
        assert_eq!(&patches.window_ends[..3], &[0, 64, 128]);
        assert_eq!(&patches.window_ends[7..9], &[448, 480]);
        assert_eq!(patches.window_ends.last(), Some(&2400));
        // Pillow + BailingMM2ImageProcessor at d5615110, rounded to BF16.
        let first = &patches.values[..PATCH_WIDTH];
        assert_eq!(
            [
                first[0],
                first[195],
                first[196],
                first[392],
                first[784],
                first[1175]
            ],
            [-1.7890625, -1.5859375, -1.7890625, -1.75, -1.4765625, -1.3671875]
        );
        assert_eq!(patches.values[16 * PATCH_WIDTH], -1.734375);
        assert_eq!(patches.values[64 * PATCH_WIDTH], 0.64453125);
    }

    #[test]
    fn vision_rotary_casts_after_rotation() {
        let coeff = std::f32::consts::FRAC_1_SQRT_2;
        let rope = Rope {
            cos: [coeff; HEAD_DIM / 2],
            sin: [coeff; HEAD_DIM / 2],
        };
        let mut head = [0.0; HEAD_DIM];
        head[0] = 1.0;
        head[HEAD_DIM / 2] = 1.0078125;
        rope.apply(&mut head);
        // PyTorch rotates in F32 and casts the result to BF16.
        assert!((head[0] - (-0.0055236816)).abs() < 0.0002, "{}", head[0]);
        assert!((head[HEAD_DIM / 2] - 1.421875).abs() < 0.004);
    }

    #[test]
    fn vision_attention_stays_inside_each_window() {
        let mut qkv = vec![0.0; 4 * QKV_WIDTH];
        for (row, value) in qkv.chunks_exact_mut(QKV_WIDTH).zip([1.0, 3.0, 10.0, 14.0]) {
            row[2 * HIDDEN..].fill(value);
        }
        let output = eager_attention(&ComputePool::new(3), &qkv, &[0, 2, 4]);
        for (row, expected) in output.chunks_exact(HIDDEN).zip([2.0, 2.0, 12.0, 12.0]) {
            assert!(row.iter().all(|&value| value == expected));
        }
    }
}
