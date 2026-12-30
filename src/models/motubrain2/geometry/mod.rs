//! DA3-LARGE-1.1 multiview patch features for the Motubrain Base checkpoint.

mod spatial;
#[cfg(test)]
mod tests;

use super::{config::MAX_TOKENS, execution::Execution, Engine};
use crate::compute::linear::LinearExecutor;
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::format::safetensors::SafetensorSource;
use crate::ops::kernel::Weight;
use crate::ops::nn::{load_float_values, AttentionSpec, Linear};
use crate::ops::rope::neox::rope_neox_apply_coefficients;
use crate::ops::{
    dot_f32, gelu_erf_inplace, layer_norm, sum_f32, sum_sq_centered_f32, sum_sq_f32, vec_add_into,
    vec_mul_inplace,
};
use image::RgbImage;
use rayon::prelude::*;
use serde::Deserialize;
use spatial::{image_patches, position_table, PATCH, PATCH_VALUES, POSITION_GRID};
use std::{path::Path, sync::Arc};

const WIDTH: usize = 1024;
const HEADS: usize = 16;
const HEAD_DIM: usize = WIDTH / HEADS;
const FFN: usize = 4 * WIDTH;
const DEPTH: usize = 24;
const ALT_START: usize = 8;
const LINEAR_TILE: usize = 256;
const PREFIX: &str = "model.backbone.pretrained";
const BLOCK_EPS: f32 = 1e-6;
const NORM_EPS: f32 = 1e-5;

#[derive(Deserialize)]
struct Da3Config {
    model_name: String,
    config: Da3Network,
}

#[derive(Deserialize)]
struct Da3Network {
    net: Da3Backbone,
}

#[derive(Deserialize)]
struct Da3Backbone {
    name: String,
    alt_start: usize,
    qknorm_start: usize,
    rope_start: usize,
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(source: &dyn TensorSource, name: &str, width: usize) -> Result<Self, String> {
        let dims = [width as u64];
        Ok(Self {
            weight: values(source, &format!("{name}.weight"), &dims)?,
            bias: values(source, &format!("{name}.bias"), &dims)?,
        })
    }

    fn apply(&self, input: &[f32], eps: f32, output: &mut [f32]) {
        layer_norm(input, &self.weight, &self.bias, eps, output);
    }
}

struct Block<'a> {
    norm1: Norm,
    qkv: Linear<'a>,
    qk_norm: Option<[Norm; 2]>,
    projection: Linear<'a>,
    scale1: Vec<f32>,
    norm2: Norm,
    up: Linear<'a>,
    down: Linear<'a>,
    scale2: Vec<f32>,
}

impl<'a> Block<'a> {
    fn load(source: &'a dyn TensorSource, index: usize) -> Result<Self, String> {
        let path = format!("{PREFIX}.blocks.{index}");
        let tensor = |suffix: &str| format!("{path}.{suffix}");
        let norm = |suffix, width| Norm::load(source, &tensor(suffix), width);
        let projection = |suffix, input, output| linear(source, &tensor(suffix), input, output);
        let scale = |suffix| values(source, &tensor(suffix), &[WIDTH as u64]);
        Ok(Self {
            norm1: norm("norm1", WIDTH)?,
            qkv: projection("attn.qkv", WIDTH, 3 * WIDTH)?,
            qk_norm: if index >= ALT_START {
                Some([
                    norm("attn.q_norm", HEAD_DIM)?,
                    norm("attn.k_norm", HEAD_DIM)?,
                ])
            } else {
                None
            },
            projection: projection("attn.proj", WIDTH, WIDTH)?,
            scale1: scale("ls1.gamma")?,
            norm2: norm("norm2", WIDTH)?,
            up: projection("mlp.fc1", WIDTH, FFN)?,
            down: projection("mlp.fc2", FFN, WIDTH)?,
            scale2: scale("ls2.gamma")?,
        })
    }

    fn forward(
        &self,
        state: &mut [f32],
        layout: &Layout,
        global: bool,
        execution: &mut Execution<'_>,
        attention_pool: &rayon::ThreadPool,
        mut project: Projections<'_, 'a>,
    ) -> Result<(), String> {
        let mut attention = {
            let mut normed = vec![0.0; state.len()];
            let normalize = |row: &[f32], out: &mut [f32]| self.norm1.apply(row, BLOCK_EPS, out);
            map_rows(attention_pool, state, &mut normed, normalize);
            let qkv = project.run(&self.qkv, &normed)?;
            drop(normed);
            let mut q = vec![0.0; state.len()];
            let mut k = vec![0.0; state.len()];
            let mut v = vec![0.0; state.len()];
            let scalar = crate::ops::scalar_mode();
            attention_pool.install(|| {
                q.par_chunks_exact_mut(WIDTH)
                    .zip(k.par_chunks_exact_mut(WIDTH))
                    .zip(v.par_chunks_exact_mut(WIDTH))
                    .zip(qkv.par_chunks_exact(3 * WIDTH))
                    .enumerate()
                    .for_each(|(row, (((q, k), v), qkv))| {
                        let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
                        let (q_in, kv) = qkv.split_at(WIDTH);
                        let (k_in, v_in) = kv.split_at(WIDTH);
                        v.copy_from_slice(v_in);
                        if let Some([qn, kn]) = &self.qk_norm {
                            layout.normalize_rotate(q_in, q, qn, row, global);
                            layout.normalize_rotate(k_in, k, kn, row, global);
                        } else {
                            q.copy_from_slice(q_in);
                            k.copy_from_slice(k_in);
                        }
                    });
            });
            drop(qkv);
            let tokens = if global {
                state.len() / WIDTH
            } else {
                layout.rows_per_view
            };
            let spec = AttentionSpec {
                query_tokens: tokens,
                key_tokens: tokens,
                query_heads: HEADS,
                key_value_heads: HEADS,
                head_dim: HEAD_DIM,
                causal: false,
                scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            };
            if global {
                execution.attend(&q, &k, &v, spec)?
            } else {
                let mut output = Vec::with_capacity(state.len());
                let per_view = layout.rows_per_view * WIDTH;
                for ((q, k), v) in q
                    .chunks_exact(per_view)
                    .zip(k.chunks_exact(per_view))
                    .zip(v.chunks_exact(per_view))
                {
                    output.extend(execution.attend(q, k, v, spec)?);
                }
                output
            }
        };
        let mut update = project.run(&self.projection, &attention)?;
        residual(attention_pool, state, &mut update, &self.scale1);
        // Reuse the attention activation storage for the second norm.
        map_rows(attention_pool, state, &mut attention, |row, out| {
            self.norm2.apply(row, BLOCK_EPS, out)
        });
        let mut hidden = project.run(&self.up, &attention)?;
        drop(attention);
        let scalar = crate::ops::scalar_mode();
        attention_pool.install(|| {
            hidden.par_chunks_mut(FFN).for_each(|row| {
                let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
                gelu_erf_inplace(row);
            })
        });
        update = project.run(&self.down, &hidden)?;
        residual(attention_pool, state, &mut update, &self.scale2);
        execution.device_linears += project.device_calls;
        Ok(())
    }

    fn linears(&self) -> [&Linear<'a>; 4] {
        [&self.qkv, &self.projection, &self.up, &self.down]
    }
}

#[derive(yoke::Yokeable)]
struct Weights<'a> {
    class: Vec<f32>,
    cameras: Vec<f32>,
    position: Vec<f32>,
    patch: Linear<'a>,
    blocks: Vec<Block<'a>>,
    norm: Norm,
}

impl<'a> Weights<'a> {
    fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let tensor = |suffix: &str| format!("{PREFIX}.{suffix}");
        let width = WIDTH as u64;
        let patch_path = tensor("patch_embed.proj.weight");
        require_tensor_type(
            source,
            &patch_path,
            &[PATCH as u64, PATCH as u64, 3, width],
            &[GGMLType::F32],
        )?;
        let bytes = source
            .tensor_slice(&patch_path)
            .ok_or_else(|| format!("Missing tensor data: {patch_path}"))?;
        let patch = Linear::from_weight(
            Weight::from_f32_bytes(bytes, PATCH_VALUES, WIDTH).ok_or("Invalid DA3 patch data")?,
            Some(values(source, &tensor("patch_embed.proj.bias"), &[width])?),
        )?;
        Ok(Self {
            class: values(source, &tensor("cls_token"), &[width, 1, 1])?,
            cameras: values(source, &tensor("camera_token"), &[width, 2, 1])?,
            position: values(
                source,
                &tensor("pos_embed"),
                &[width, (POSITION_GRID * POSITION_GRID + 1) as u64, 1],
            )?,
            patch,
            blocks: (0..DEPTH)
                .map(|index| Block::load(source, index))
                .collect::<Result<_, _>>()?,
            norm: Norm::load(source, &tensor("norm"), WIDTH)?,
        })
    }
}

fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    input: usize,
    output: usize,
) -> Result<Linear<'a>, String> {
    let weight = format!("{name}.weight");
    let bias = format!("{name}.bias");
    require_tensor_type(
        source,
        &weight,
        &[input as u64, output as u64],
        &[GGMLType::F32],
    )?;
    require_tensor_type(source, &bias, &[output as u64], &[GGMLType::F32])?;
    let layer = Linear::from_source(source, &weight, Some(&bias), input, output)?;
    if layer
        .bias()
        .is_some_and(|bias| bias.iter().any(|x| !x.is_finite()))
    {
        return Err(format!("Non-finite DA3 bias: {bias}"));
    }
    Ok(layer)
}

fn values(source: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    require_tensor_type(source, name, dims, &[GGMLType::F32])?;
    let values = load_float_values(source, name, dims)?;
    if values.iter().any(|x| !x.is_finite()) {
        return Err(format!("Non-finite DA3 tensor: {name}"));
    }
    Ok(values)
}

/// Native F32 backbone for the published DA3-LARGE-1.1 safetensors checkpoint.
pub struct GeometryEncoder {
    weights: yoke::Yoke<Weights<'static>, Box<dyn TensorSource>>,
    pool: Arc<ComputePool>,
    attention_pool: rayon::ThreadPool,
    policy: ComputePolicy,
}

impl GeometryEncoder {
    pub fn open(
        source: &Path,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        Engine::validate_compute(policy)?;
        let (config, tensors) = if source.is_dir() {
            (source.join("config.json"), source.join("model.safetensors"))
        } else {
            (source.with_file_name("config.json"), source.to_owned())
        };
        let root = config.parent().ok_or("DA3 config has no parent")?;
        let config: Da3Config =
            serde_json::from_str(&super::read_metadata(root, "config.json")?)
                .map_err(|error| format!("Parse DA3 {}: {error}", config.display()))?;
        let backbone = config.config.net;
        if config.model_name != "da3-large"
            || backbone.name != "vitl"
            || [
                backbone.alt_start,
                backbone.qknorm_start,
                backbone.rope_start,
            ] != [ALT_START; 3]
        {
            return Err("Expected the DA3-LARGE-1.1 ViT-L/14 backbone configuration".into());
        }
        let source = Box::new(SafetensorSource::open(&[tensors])?) as Box<dyn TensorSource>;
        let weights = yoke::Yoke::try_attach_to_cart(source, |src| Weights::load(src))?;
        let attention_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(pool.n_threads())
            .build()
            .map_err(|error| format!("DA3 CPU attention pool: {error}"))?;
        Ok(Self {
            weights,
            pool,
            attention_pool,
            policy,
        })
    }

    /// `frames` contains the latest prepared RGB view per camera, in profile order.
    /// `size` is [height, width]. Exports are [requested layer][view-major patch][channel].
    pub fn encode(
        &self,
        frames: &[RgbImage],
        layers: &[usize],
        size: [usize; 2],
    ) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let views = frames.len();
        let grid = geometry_grid(views, layers, size)?;
        if frames
            .iter()
            .any(|frame| frame.width() == 0 || frame.height() == 0)
        {
            return Err("DA3 frames must have nonempty height and width".into());
        }
        let layout = Layout::new(grid);
        let rows = views * layout.rows_per_view;
        let weights = self.weights.get();
        let mut execution = Execution::new(
            self.policy,
            self.pool.clone(),
            &self.attention_pool,
            WIDTH,
            rows,
            rows,
        )
        .map_err(|error| format!("DA3 attention: {error}"))?;
        let mut state = self.embed(weights, frames, size, &layout, &mut execution)?;
        let mut reference = 0;
        let mut exports = vec![Vec::new(); layers.len()];
        let last = layers.iter().copied().max().unwrap();
        for (index, block) in weights.blocks[..last].iter().enumerate() {
            let per_view = layout.rows_per_view * WIDTH;
            // The official backbone selects a reference before the last local
            // block that uses the learned class token. Camera tokens enter one
            // block later, when the alternating attention schedule starts.
            if index + 1 == ALT_START && views >= 3 {
                let classes = state
                    .chunks_exact(per_view)
                    .map(|view| &view[..WIDTH])
                    .collect::<Vec<_>>();
                reference = reference_view(&classes);
                // Put the chosen reference first and keep the other views stable.
                state[..(reference + 1) * per_view].rotate_right(per_view);
            }
            if index == ALT_START {
                for (view, values) in state.chunks_exact_mut(per_view).enumerate() {
                    let token = if view == 0 {
                        &weights.cameras[..WIDTH]
                    } else {
                        &weights.cameras[WIDTH..]
                    };
                    values[..WIDTH].copy_from_slice(token);
                }
            }
            let global = index >= ALT_START && index % 2 == 1;
            let project = Projections::new(self.policy, &block.linears(), self.pool.clone())?;
            block
                .forward(
                    &mut state,
                    &layout,
                    global,
                    &mut execution,
                    &self.attention_pool,
                    project,
                )
                .map_err(|error| format!("DA3 block {}: {error}", index + 1))?;
            if let Some(slot) = layers.iter().position(|&layer| layer == index + 1) {
                exports[slot] = self.export(&state, reference, &layout, &weights.norm)?;
            }
        }
        let device = execution.device_attention + execution.device_linears > 0;
        self.policy.trace(
            "motubrain2.da3",
            if device {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            rows,
        );
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            eprintln!(
                "motubrain2.da3 reference_view={reference} device_linears={} device_attention={}",
                execution.device_linears, execution.device_attention
            );
        }
        Ok(exports)
    }

    fn embed(
        &self,
        weights: &Weights<'_>,
        frames: &[RgbImage],
        size: [usize; 2],
        layout: &Layout,
        execution: &mut Execution<'_>,
    ) -> Result<Vec<f32>, String> {
        let position = position_table(&weights.position, layout.grid, WIDTH);
        let mut state = Vec::with_capacity(frames.len() * layout.rows_per_view * WIDTH);
        let mut projection = Projections::new(self.policy, &[&weights.patch], self.pool.clone())?;
        for frame in frames {
            let patches = image_patches(
                frame.as_raw(),
                [frame.height() as usize, frame.width() as usize],
                size,
            );
            let features = projection.run(&weights.patch, &patches)?;
            let offset = state.len();
            state.extend_from_slice(&weights.class);
            state.extend(features);
            vec_add_into(&position, &mut state[offset..]);
        }
        execution.device_linears += projection.device_calls;
        Ok(state)
    }

    fn export(
        &self,
        state: &[f32],
        reference: usize,
        layout: &Layout,
        norm: &Norm,
    ) -> Result<Vec<Vec<f32>>, String> {
        let rows = layout.rows_per_view - 1;
        let views = state.len() / (WIDTH * layout.rows_per_view);
        let patches = self.attention_pool.install(|| {
            (0..views * rows)
                .into_par_iter()
                .map(|index| {
                    let (view, patch) = (index / rows, index % rows);
                    let reordered = if view < reference {
                        view + 1
                    } else if view == reference {
                        0
                    } else {
                        view
                    };
                    let start = (reordered * layout.rows_per_view + patch + 1) * WIDTH;
                    let mut output = vec![0.0; WIDTH];
                    norm.apply(&state[start..start + WIDTH], NORM_EPS, &mut output);
                    output
                })
                .collect::<Vec<_>>()
        });
        if patches.iter().flatten().any(|x| !x.is_finite()) {
            return Err("DA3 returned non-finite geometry features".into());
        }
        Ok(patches)
    }
}

struct Projections<'m, 'w> {
    executor: LinearExecutor<'m, 'w>,
    device_calls: usize,
}

impl<'m, 'w> Projections<'m, 'w> {
    fn new(
        policy: ComputePolicy,
        linears: &[&'m Linear<'w>],
        pool: Arc<ComputePool>,
    ) -> Result<Self, String> {
        let bindings = linears.iter().map(|linear| linear.binding()).collect();
        let executor = LinearExecutor::new(policy, bindings, LINEAR_TILE, pool)
            .map_err(|error| format!("DA3 projections: {error}"))?;
        Ok(Self {
            executor,
            device_calls: 0,
        })
    }

    fn run(&mut self, linear: &Linear<'w>, input: &[f32]) -> Result<Vec<f32>, String> {
        let (width, columns) = (linear.n_in(), linear.n_out());
        let mut output = vec![0.0; input.len() / width * columns];
        let id = self
            .executor
            .id_for(linear.binding().weight)
            .map_err(|error| error.to_string())?;
        for (x, y) in input
            .chunks(LINEAR_TILE * width)
            .zip(output.chunks_mut(LINEAR_TILE * columns))
        {
            let backend = self
                .executor
                .run(id, x, x.len() / width, y)
                .map_err(|error| error.to_string())?;
            self.device_calls += usize::from(backend == UsedBackend::Vulkan);
            if let Some(bias) = linear.bias() {
                for row in y.chunks_exact_mut(columns) {
                    vec_add_into(bias, row);
                }
            }
        }
        Ok(output)
    }
}

type AxisRope = ([f32; HEAD_DIM / 4], [f32; HEAD_DIM / 4]);

struct Layout {
    grid: [usize; 2],
    rows_per_view: usize,
    rope: Vec<AxisRope>,
}

impl Layout {
    fn new(grid: [usize; 2]) -> Self {
        let [height, width] = grid;
        let rope = (0..=height.max(width))
            .map(|position| {
                let mut cos = [0.0; HEAD_DIM / 4];
                let mut sin = [0.0; HEAD_DIM / 4];
                for band in 0..HEAD_DIM / 4 {
                    let power = band as f32 / (HEAD_DIM / 4) as f32;
                    let angle = position as f32 / 100.0f32.powf(power);
                    (cos[band], sin[band]) = crate::ops::rope_sin_cos(angle);
                }
                (cos, sin)
            })
            .collect();
        Self {
            grid,
            rows_per_view: 1 + height * width,
            rope,
        }
    }

    fn normalize_rotate(
        &self,
        input: &[f32],
        output: &mut [f32],
        norm: &Norm,
        row: usize,
        global: bool,
    ) {
        let token = row % self.rows_per_view;
        let [y, x] = if token == 0 {
            [0, 0]
        } else if global {
            [1, 1]
        } else {
            [
                1 + (token - 1) / self.grid[1],
                1 + (token - 1) % self.grid[1],
            ]
        };
        for (input, head) in input
            .chunks_exact(HEAD_DIM)
            .zip(output.chunks_exact_mut(HEAD_DIM))
        {
            norm.apply(input, NORM_EPS, head);
            if token != 0 {
                let halves = head.split_at_mut(HEAD_DIM / 2);
                let (cy, sy) = &self.rope[y];
                let (cx, sx) = &self.rope[x];
                rope_neox_apply_coefficients(halves.0, HEAD_DIM / 2, cy, sy);
                rope_neox_apply_coefficients(halves.1, HEAD_DIM / 2, cx, sx);
            }
        }
    }
}

fn geometry_grid(
    views: usize,
    layers: &[usize],
    [height, width]: [usize; 2],
) -> Result<[usize; 2], String> {
    if views == 0 {
        return Err("DA3 requires at least one observed view".into());
    }
    if layers.is_empty()
        || layers.iter().enumerate().any(|(i, &layer)| {
            !(ALT_START + 2..=DEPTH).contains(&layer)
                || layer % 2 != 0
                || layers[..i].contains(&layer)
        })
    {
        return Err(
            "DA3 layers must be distinct one-based global-attention layers (10, 12, ..., 24)"
                .into(),
        );
    }
    if height == 0 || width == 0 || !height.is_multiple_of(PATCH) || !width.is_multiple_of(PATCH) {
        return Err(
            "DA3 geometry_size must contain positive multiples of 14 in [height, width] order"
                .into(),
        );
    }
    let grid = [height / PATCH, width / PATCH];
    if grid[0]
        .checked_mul(grid[1])
        .and_then(|rows| rows.checked_mul(views))
        .is_none_or(|rows| rows > MAX_TOKENS)
    {
        return Err(format!(
            "DA3 supports at most {MAX_TOKENS} geometry patches across views"
        ));
    }
    Ok(grid)
}

fn reference_view(classes: &[&[f32]]) -> usize {
    // Upstream starts the feature-dependent saddle selection with three views.
    if classes.len() < 3 {
        return 0;
    }
    let norms: Vec<f32> = classes
        .iter()
        .map(|v| (sum_sq_f32(v) as f32).sqrt())
        .collect();
    let normalized: Vec<Vec<f32>> = classes
        .iter()
        .zip(&norms)
        .map(|(v, norm)| v.iter().map(|x| x / norm).collect())
        .collect();
    let width = classes[0].len();
    let similarity: Vec<f32> = normalized
        .iter()
        .map(|row| {
            let sum = normalized
                .iter()
                .map(|other| dot_f32(row, other, width))
                .sum::<f32>();
            (sum - 1.0) / (classes.len() - 1) as f32
        })
        .collect();
    let variance: Vec<f32> = normalized
        .iter()
        .map(|row| {
            let mean = (sum_f32(row) / width as f64) as f32;
            (sum_sq_centered_f32(row, mean) / (width - 1) as f64) as f32
        })
        .collect();
    let mut score = vec![0.0; classes.len()];
    for metric in [norms, similarity, variance] {
        let min = metric.iter().copied().fold(f32::INFINITY, f32::min);
        let max = metric.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (score, value) in score.iter_mut().zip(metric) {
            *score += ((value - min) / (max - min + 1e-8) - 0.5).abs();
        }
    }
    let mut best = 0;
    for i in 1..score.len() {
        if score[i] < score[best] {
            best = i;
        }
    }
    best
}

fn map_rows(
    pool: &rayon::ThreadPool,
    input: &[f32],
    output: &mut [f32],
    f: impl Fn(&[f32], &mut [f32]) + Sync,
) {
    pool.install(|| {
        output
            .par_chunks_exact_mut(WIDTH)
            .zip(input.par_chunks_exact(WIDTH))
            .for_each(|(out, row)| f(row, out))
    });
}

fn residual(pool: &rayon::ThreadPool, state: &mut [f32], update: &mut [f32], scale: &[f32]) {
    let scalar = crate::ops::scalar_mode();
    pool.install(|| {
        state
            .par_chunks_exact_mut(WIDTH)
            .zip(update.par_chunks_exact_mut(WIDTH))
            .for_each(|(state, update)| {
                let _numerics = crate::ops::ScalarDispatchScope::new(scalar);
                vec_mul_inplace(scale, update);
                vec_add_into(update, state);
            })
    });
}
