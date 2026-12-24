use super::trunk::{linear, vector};
use crate::compute::{linear::LinearExecutor, ComputePolicy, UsedBackend};
use crate::core::tensor::{load_f32_tensor, GGMLType, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{attention_on_cpu, layer_norm_rows, AttentionSpec, Linear};
use crate::ops::{gelu_erf_inplace, rope_norm, vec_add_into};
use image::{imageops::FilterType, RgbImage};
use rayon::prelude::*;
use std::{ops::Range, sync::Arc};

const PATCH: usize = 14;
const WIDTH: usize = 1536;
const HEADS: usize = 16;
const FF: usize = 8960;
const DEPTH: usize = 50;
const POS_SIDE: usize = 32;
const MERGE: usize = 2;
const PROJECTOR: usize = 4096;
const LINEAR_TILE: usize = 128;
const VIDEO_POOL: usize = 2;

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(source: &dyn TensorSource, name: &str) -> Result<Self, String> {
        Ok(Self {
            weight: vector(source, &format!("{name}.weight"), WIDTH)?,
            bias: vector(source, &format!("{name}.bias"), WIDTH)?,
        })
    }

    fn apply(&self, input: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        layer_norm_rows(
            input,
            input.len() / WIDTH,
            Some(&self.weight),
            Some(&self.bias),
            eps,
        )
    }
}

struct Block<'a> {
    norm1: Norm,
    norm2: Norm,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

pub(super) struct Vision<'a> {
    patch_first: Linear<'a>,
    patch_second: Linear<'a>,
    positions: Vec<f32>,
    blocks: Vec<Block<'a>>,
    pre: Norm,
    post: Norm,
    first: Linear<'a>,
    second: Linear<'a>,
    output: Linear<'a>,
    eps: f32,
}

impl<'a> Vision<'a> {
    pub fn load(source: &'a dyn TensorSource, text_width: usize) -> Result<Self, String> {
        if source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some("clip")
            || source
                .metadata("clip.vision.projector_type")
                .and_then(MetaValue::to_string_val)
                != Some("muse-glimmer-1.5")
        {
            return Err("Muse Glimmer requires a muse-glimmer-1.5 vision mmproj".into());
        }
        for (key, expected) in [
            ("projection_dim", text_width),
            ("patch_size", PATCH),
            ("embedding_length", WIDTH),
            ("feed_forward_length", FF),
            ("block_count", DEPTH),
            ("attention.head_count", HEADS),
            ("spatial_merge_size", MERGE),
        ] {
            let key = format!("clip.vision.{key}");
            if source.metadata(&key).and_then(MetaValue::to_u64) != Some(expected as u64) {
                return Err(format!("Muse Glimmer mmproj requires {key}={expected}"));
            }
        }
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            if !source
                .metadata(key)
                .and_then(MetaValue::to_arr)
                .is_some_and(|v| v.len() == 3 && v.iter().all(|x| x.to_f64() == Some(0.5)))
            {
                return Err(format!(
                    "Muse Glimmer mmproj requires {key}=[0.5, 0.5, 0.5]"
                ));
            }
        }
        let eps = source
            .metadata("clip.vision.attention.layer_norm_epsilon")
            .and_then(MetaValue::to_f64)
            .map(|v| v as f32)
            .filter(|&v| v.is_finite() && v > 0.0)
            .ok_or("Invalid Muse Glimmer vision LayerNorm epsilon")?;
        let blocks = (0..DEPTH)
            .map(|layer| {
                let prefix = format!("v.blk.{layer}");
                let matrix = |name, n, m| {
                    linear(
                        source,
                        &format!("{prefix}.{name}.weight"),
                        &[n, m],
                        m,
                        Some(&format!("{prefix}.{name}.bias")),
                    )
                };
                Ok(Block {
                    norm1: Norm::load(source, &format!("{prefix}.ln1"))?,
                    norm2: Norm::load(source, &format!("{prefix}.ln2"))?,
                    q: matrix("attn_q", WIDTH, WIDTH)?,
                    k: matrix("attn_k", WIDTH, WIDTH)?,
                    v: matrix("attn_v", WIDTH, WIDTH)?,
                    out: matrix("attn_out", WIDTH, WIDTH)?,
                    up: matrix("ffn_up", WIDTH, FF)?,
                    down: matrix("ffn_down", FF, WIDTH)?,
                })
            })
            .collect::<Result<_, String>>()?;
        let patch = |name| linear(source, name, &[PATCH, PATCH, 3, WIDTH], WIDTH, None);
        let matrix = |name, n, m| linear(source, name, &[n, m], m, None);
        Ok(Self {
            patch_first: patch("v.patch_embd.weight")?,
            patch_second: patch("v.patch_embd.weight.1")?,
            positions: load_f32_tensor(
                source,
                "v.position_embd.weight",
                &[WIDTH as u64, (POS_SIDE * POS_SIDE) as u64],
            )?,
            blocks,
            pre: Norm::load(source, "v.pre_ln")?,
            post: Norm::load(source, "v.post_ln")?,
            first: matrix("mm.0.weight", WIDTH * MERGE * MERGE, PROJECTOR)?,
            second: matrix("mm.1.weight", PROJECTOR, PROJECTOR)?,
            output: matrix("mm.2.weight", PROJECTOR, text_width)?,
            eps,
        })
    }

    pub fn executor(
        &self,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<LinearExecutor<'_, 'a>, String> {
        let bindings = [
            &self.patch_first,
            &self.patch_second,
            &self.first,
            &self.second,
            &self.output,
        ]
        .into_iter()
        .chain(
            self.blocks
                .iter()
                .flat_map(|b| [&b.q, &b.k, &b.v, &b.out, &b.up, &b.down]),
        )
        .map(Linear::binding)
        .collect();
        LinearExecutor::new_with_prepared_lowbit_device(policy, bindings, LINEAR_TILE, pool)
            .map_err(|e| format!("Muse Glimmer mmproj projections: {e}"))
    }

    pub fn encode(
        &self,
        exec: &mut LinearExecutor<'_, 'a>,
        first: &RgbImage,
        second: Option<&RgbImage>,
    ) -> Result<Vec<f32>, String> {
        let video = second.is_some();
        if second.is_some_and(|other| first.dimensions() != other.dimensions()) {
            return Err("Muse Glimmer video frames must use a shared grid".into());
        }
        let (w, h) = target_dimensions(first.width(), first.height(), video)?;
        let grid = Grid::new(w as usize / PATCH, h as usize / PATCH);
        let input = patches(first, w, h, &grid.order, self.patch_first.ggml_type());
        let [mut x] = project([&self.patch_first], exec, &input)?;
        let next =
            second.map(|frame| patches(frame, w, h, &grid.order, self.patch_second.ggml_type()));
        let [other] = project(
            [&self.patch_second],
            exec,
            next.as_deref().unwrap_or(&input),
        )?;
        vec_add_into(&other, &mut x);
        for (&index, row) in grid.order.iter().zip(x.chunks_exact_mut(WIDTH)) {
            add_position(&self.positions, row, &grid, index);
        }
        #[cfg(feature = "parity-trace")]
        super::trace("muse-glimmer.after_posemb", None, grid.order.len(), &x);
        x = self.pre.apply(&x, self.eps)?;
        let head_dim = WIDTH / HEADS;
        for (layer, block) in self.blocks.iter().enumerate() {
            let norm = block.norm1.apply(&x, self.eps)?;
            let [mut q, mut k, v] = project([&block.q, &block.k, &block.v], exec, &norm)?;
            for (index, &raster) in grid.order.iter().enumerate() {
                let col = raster % grid.width;
                let row = raster / grid.width;
                for data in [&mut q, &mut k] {
                    for head in data[index * WIDTH..(index + 1) * WIDTH].chunks_exact_mut(head_dim)
                    {
                        let (x, y) = head.split_at_mut(head_dim / 2);
                        rope_norm(x, col + 1, head_dim / 2, 10_000.);
                        rope_norm(y, row + 1, head_dim / 2, 10_000.);
                    }
                }
            }
            let mut attn = vec![0.0; q.len()];
            let full = [0..grid.order.len()];
            let windows = if (layer + 1) % 4 == 0 || layer + 1 == DEPTH {
                &full[..]
            } else {
                &grid.windows
            };
            for range in windows {
                let cols = range.start * WIDTH..range.end * WIDTH;
                let spec = AttentionSpec {
                    query_tokens: 1,
                    key_tokens: range.len(),
                    query_heads: HEADS,
                    key_value_heads: HEADS,
                    head_dim,
                    scale: (head_dim as f32).sqrt().recip(),
                    causal: false,
                };
                attn[cols.clone()]
                    .par_chunks_exact_mut(WIDTH)
                    .zip(q[cols.clone()].par_chunks_exact(WIDTH))
                    .try_for_each(|(out, q)| {
                        out.copy_from_slice(&attention_on_cpu(
                            q,
                            &k[cols.clone()],
                            &v[cols.clone()],
                            spec,
                        )?);
                        Ok::<_, String>(())
                    })?;
            }
            let [out] = project([&block.out], exec, &attn)?;
            vec_add_into(&out, &mut x);

            let norm = block.norm2.apply(&x, self.eps)?;
            for (input, output) in norm
                .chunks(LINEAR_TILE * WIDTH)
                .zip(x.chunks_mut(LINEAR_TILE * WIDTH))
            {
                let rows = input.len() / WIDTH;
                let [mut up] = Linear::forward_group([&block.up], exec, input, rows)?;
                gelu_erf_inplace(&mut up);
                let [down] = Linear::forward_group([&block.down], exec, &up, rows)?;
                vec_add_into(&down, output);
            }
            #[cfg(feature = "parity-trace")]
            if layer == 0 || layer + 1 == DEPTH {
                super::trace("muse-glimmer.layer_out", Some(layer), grid.order.len(), &x);
            }
        }
        x = self.post.apply(&x, self.eps)?;
        let shuffled = grid.merge(&x, if video { VIDEO_POOL } else { 1 });
        #[cfg(feature = "parity-trace")]
        super::trace(
            "muse-glimmer.encoder_out",
            None,
            shuffled.len() / (WIDTH * MERGE * MERGE),
            &shuffled,
        );
        let [mut x] = project([&self.first], exec, &shuffled)?;
        gelu_erf_inplace(&mut x);
        let [mut x] = project([&self.second], exec, &x)?;
        gelu_erf_inplace(&mut x);
        let [result] = project([&self.output], exec, &x)?;
        exec.policy().trace(
            "muse-glimmer.vision.linear",
            if exec.uses_vulkan() {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            grid.order.len(),
        );
        #[cfg(feature = "parity-trace")]
        super::trace(
            "muse-glimmer.vision",
            None,
            result.len() / self.output.n_out(),
            &result,
        );
        Ok(result)
    }
}

fn project<'a, const N: usize>(
    layers: [&Linear<'a>; N],
    exec: &mut LinearExecutor<'_, 'a>,
    input: &[f32],
) -> Result<[Vec<f32>; N], String> {
    let width = layers[0].n_in();
    let mut output =
        std::array::from_fn(|i| Vec::with_capacity(input.len() / width * layers[i].n_out()));
    for tile in input.chunks(LINEAR_TILE * width) {
        for (result, values) in output.iter_mut().zip(Linear::forward_group(
            layers,
            exec,
            tile,
            tile.len() / width,
        )?) {
            result.extend(values);
        }
    }
    Ok(output)
}

pub(crate) fn target_dimensions(w: u32, h: u32, video: bool) -> Result<(u32, u32), String> {
    if w == 0 || h == 0 {
        return Err("Muse Glimmer media has an empty raster".into());
    }
    let step = PATCH * MERGE * if video { VIDEO_POOL } else { 1 };
    let cap = if video { 256 } else { 4096 };
    let (mut cols, mut rows) = (f64::from(w) / step as f64, f64::from(h) / step as f64);
    if rows * cols > cap as f64 {
        let ratio = cols / rows;
        rows = (cap as f64 / ratio).sqrt();
        cols = rows * ratio;
    }
    let ratio = f64::from(h) / f64::from(w);
    let mut best = None;
    for r in [rows.floor() as usize, rows.ceil() as usize] {
        for c in [cols.floor() as usize, cols.ceil() as usize] {
            let area = r * c;
            if area == 0 || area > cap {
                continue;
            }
            let error = (r as f64 / c as f64 - ratio).abs();
            if best.is_none_or(|(e, n, _, _)| error < e || (error == e && area > n)) {
                best = Some((error, area, c, r));
            }
        }
    }
    let (_, _, c, r) = best.unwrap_or_else(|| {
        let r = (rows.round() as usize).clamp(1, cap);
        (0.0, 0, (cols.round() as usize).clamp(1, cap / r), r)
    });
    Ok(((c * step) as u32, (r * step) as u32))
}

pub(super) fn output_rows(w: u32, h: u32, video: bool) -> Result<usize, String> {
    let (width, height) = target_dimensions(w, h, video)?;
    let step = PATCH * MERGE * if video { VIDEO_POOL } else { 1 };
    Ok(width as usize / step * (height as usize / step))
}

fn patches(image: &RgbImage, w: u32, h: u32, order: &[usize], dtype: GGMLType) -> Vec<f32> {
    let resized;
    let image = if image.dimensions() == (w, h) {
        image
    } else {
        resized = image::imageops::resize(image, w, h, FilterType::Lanczos3);
        &resized
    };
    // Temporal convolution unfolds pixels to F16, except for BF16 kernels with F32 im2col.
    let normalized: [f32; 256] = std::array::from_fn(|channel| {
        let value = (channel as f32 / 255. - 0.5) * 2.;
        if dtype == GGMLType::BF16 {
            value
        } else {
            half::f16::from_f32(value).to_f32()
        }
    });
    let mut out = Vec::with_capacity(order.len() * PATCH * PATCH * 3);
    let cols = w as usize / PATCH;
    for &i in order {
        let x0 = i % cols * PATCH;
        let y0 = i / cols * PATCH;
        for c in 0..3 {
            for y in y0..y0 + PATCH {
                for x in x0..x0 + PATCH {
                    out.push(normalized[image.get_pixel(x as u32, y as u32)[c] as usize]);
                }
            }
        }
    }
    out
}

struct Grid {
    width: usize,
    height: usize,
    order: Vec<usize>,
    inverse: Vec<usize>,
    windows: Vec<Range<usize>>,
}

impl Grid {
    fn new(width: usize, height: usize) -> Self {
        let mut order = Vec::with_capacity(width * height);
        let mut windows = Vec::new();
        for y in (0..height).step_by(POS_SIDE) {
            for x in (0..width).step_by(POS_SIDE) {
                let start = order.len();
                for row in y..(y + POS_SIDE).min(height) {
                    order.extend((x..(x + POS_SIDE).min(width)).map(|col| row * width + col));
                }
                windows.push(start..order.len());
            }
        }
        let mut inverse = vec![0; order.len()];
        for (index, &raster) in order.iter().enumerate() {
            inverse[raster] = index;
        }
        Self {
            width,
            height,
            order,
            inverse,
            windows,
        }
    }

    fn merge(&self, values: &[f32], pool: usize) -> Vec<f32> {
        let step = MERGE * pool;
        let mut merged = vec![0.0; values.len() / (pool * pool)];
        for (row, out) in merged.chunks_exact_mut(WIDTH * MERGE * MERGE).enumerate() {
            let x = row % (self.width / step) * step;
            let y = row / (self.width / step) * step;
            for dy in 0..MERGE {
                for dx in 0..MERGE {
                    let lane = dy * MERGE + dx;
                    for py in 0..pool {
                        for px in 0..pool {
                            let raster = (y + dy * pool + py) * self.width + x + dx * pool + px;
                            let start = self.inverse[raster] * WIDTH;
                            for (chan, value) in values[start..start + WIDTH].iter().enumerate() {
                                out[chan * MERGE * MERGE + lane] += *value;
                            }
                        }
                    }
                }
            }
            if pool != 1 {
                out.iter_mut().for_each(|v| *v /= (pool * pool) as f32);
            }
        }
        merged
    }
}

fn add_position(table: &[f32], row: &mut [f32], grid: &Grid, index: usize) {
    let coord = |i, size| {
        let xy = ((i as f32 + 0.5) * POS_SIDE as f32 / size as f32 - 0.5)
            .clamp(0.0, (POS_SIDE - 1) as f32);
        let lo = xy as usize;
        (lo, (lo + 1).min(POS_SIDE - 1), xy.fract())
    };
    let (x0, x1, dx) = coord(index % grid.width, grid.width);
    let (y0, y1, dy) = coord(index / grid.width, grid.height);
    for (i, value) in row.iter_mut().enumerate() {
        let at = |x, y| table[(y * POS_SIDE + x) * WIDTH + i];
        *value += at(x0, y0) * (1.0 - dx) * (1.0 - dy)
            + at(x1, y0) * dx * (1.0 - dy)
            + at(x0, y1) * (1.0 - dx) * dy
            + at(x1, y1) * dx * dy;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_input_precision_depends_on_the_convolution_format() {
        let image = RgbImage::from_pixel(14, 14, image::Rgb([236, 25, 21]));
        let half = patches(&image, 14, 14, &[0], GGMLType::F32);
        let full = patches(&image, 14, 14, &[0], GGMLType::BF16);
        assert!((half[0] - 0.8510742).abs() < 1e-5);
        assert!((full[0] - 0.8509804).abs() < 1e-5);
        assert!((half[PATCH * PATCH] + 0.80371094).abs() < 1e-5);
    }

    #[test]
    fn media_grid_and_channel_outer_merge() {
        assert_eq!(output_rows(112, 56, false).unwrap(), 8);
        assert_eq!(output_rows(112, 56, true).unwrap(), 2);
        assert_eq!(target_dimensions(1366, 768, true).unwrap(), (1176, 672));
        assert!(output_rows(0, 56, true).is_err());
        let grid = Grid::new(36, 4);
        assert_eq!(grid.windows, [0..128, 128..144]);
        let data = grid
            .order
            .iter()
            .flat_map(|&i| std::iter::repeat_n(i as f32, WIDTH))
            .collect::<Vec<_>>();
        let merged = grid.merge(&data, 2);
        let expected = [18.5, 20.5, 90.5, 92.5, 18.5, 20.5, 90.5, 92.5];
        for (actual, expected) in merged[..8].iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5);
        }
    }
}
