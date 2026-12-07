use super::{trace, CHANNELS, FRAMES, WINDOW};
use crate::compute::linear::LinearExecutor;
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::nn::{
    attention_online, conv2d, layer_norm_rows, load_float_values, rms_norm_rows, AttentionSpec,
    Linear,
};
use crate::ops::{gelu_inplace, silu_inplace};
use std::collections::BTreeMap;
use std::sync::Arc;

const DIM: usize = 3072;
const HEAD: usize = 128;
const HEADS: usize = 24;
const FFN: usize = 14336;
const TEXT: usize = 4096;
const FREQ: usize = 256;
const LAYERS: usize = 30;
const EPS: f32 = 1e-6;
const PATCH: usize = CHANNELS * 4;

type Executor<'a> = LinearExecutor<'a, 'a>;

pub(super) struct Dit<'a> {
    weights: BTreeMap<String, Linear<'a>>,
    small: BTreeMap<String, Vec<f32>>,
    stages: [Conv<'a>; 2],
    pool: Arc<ComputePool>,
}

pub(super) struct Conv<'a> {
    source: &'a dyn TensorSource,
    name: String,
    shape: [usize; 4],
    bias: Option<Vec<f32>>,
}

impl<'a> Conv<'a> {
    pub fn load(
        source: &'a dyn TensorSource,
        name: String,
        dims: [usize; 4],
        bias: bool,
    ) -> Result<Self, String> {
        let weight = name.clone() + ".weight";
        let shape = dims.iter().rev().map(|&x| x as u64).collect::<Vec<_>>();
        let info = source
            .tensor_info(&weight)
            .ok_or_else(|| format!("Missing tensor: {weight}"))?;
        if info.dims != shape
            || !matches!(
                info.ggml_type,
                crate::GGMLType::F32 | crate::GGMLType::F16 | crate::GGMLType::BF16
            )
            || info.checked_nbytes() != source.tensor_slice(&weight).map(|bytes| bytes.len() as u64)
        {
            return Err(format!("Invalid Iris convolution: {weight}"));
        }
        let bias = bias
            .then(|| load_float_values(source, &(name + ".bias"), &[dims[0] as u64]))
            .transpose()?;
        Ok(Self {
            source,
            name: weight,
            shape: dims,
            bias,
        })
    }

    pub fn run(
        &self,
        pool: &ComputePool,
        input: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, String> {
        let dims = self.shape.map(|x| x as u64);
        let weight = load_float_values(
            self.source,
            &self.name,
            &[dims[3], dims[2], dims[1], dims[0]],
        )?;
        conv2d(
            pool,
            input,
            [self.shape[1], height, width],
            &weight,
            self.shape,
            self.bias.as_deref(),
            [1, 1],
            [self.shape[2] / 2, self.shape[3] / 2],
            [1, 1],
            1,
        )
        .map(|(output, _)| output)
    }
}

impl<'a> Dit<'a> {
    pub fn load(source: &'a dyn TensorSource, pool: Arc<ComputePool>) -> Result<Self, String> {
        let mut weights = BTreeMap::new();
        let mut small = BTreeMap::new();
        let mut linear = |name: &str, input, output| -> Result<(), String> {
            weights.insert(
                name.to_owned(),
                Linear::from_source(
                    source,
                    &format!("iris.{name}.weight"),
                    Some(&format!("iris.{name}.bias")),
                    input,
                    output,
                )?,
            );
            Ok(())
        };
        let mut values = |name: &str, shape: &[u64]| -> Result<(), String> {
            small.insert(
                name.to_owned(),
                load_float_values(source, &format!("iris.{name}"), shape)?,
            );
            Ok(())
        };
        linear("patch_embedding", PATCH, DIM)?;
        linear("text_embedding.0", TEXT, DIM)?;
        linear("text_embedding.2", DIM, DIM)?;
        linear("time_embedding.0", FREQ, DIM)?;
        linear("time_embedding.2", DIM, DIM)?;
        linear("time_projection.1", DIM, 6 * DIM)?;
        linear("head.head", DIM, PATCH)?;
        values("head.modulation", &[DIM as u64, 2, 1])?;
        linear("act_control_adapter.conv", 32 * 16 * 16 * 4, DIM)?;
        for layer in 0..LAYERS {
            let prefix = format!("blocks.{layer}");
            for attention in ["self_attn", "cross_attn"] {
                for projection in ["q", "k", "v", "o"] {
                    linear(&format!("{prefix}.{attention}.{projection}"), DIM, DIM)?;
                }
                for norm in ["norm_q", "norm_k"] {
                    values(
                        &format!("{prefix}.{attention}.{norm}.weight"),
                        &[DIM as u64],
                    )?;
                }
            }
            linear(&format!("{prefix}.ffn.0"), DIM, FFN)?;
            linear(&format!("{prefix}.ffn.2"), FFN, DIM)?;
            values(&format!("{prefix}.norm3.weight"), &[DIM as u64])?;
            values(&format!("{prefix}.norm3.bias"), &[DIM as u64])?;
            values(&format!("{prefix}.modulation"), &[DIM as u64, 6, 1])?;
        }
        let prefix = "iris.act_control_adapter.residual_blocks.0";
        let stages = [
            Conv::load(source, format!("{prefix}.conv1"), [DIM, DIM, 3, 3], true)?,
            Conv::load(source, format!("{prefix}.conv2"), [DIM, DIM, 3, 3], true)?,
        ];
        Ok(Self {
            weights,
            small,
            stages,
            pool,
        })
    }

    pub fn executor(&'a self, policy: ComputePolicy) -> Result<Executor<'a>, String> {
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Iris strict Vulkan cannot run with RMI_SCALAR enabled".into());
        }
        // Preserve F32 activations through the repeated denoising steps.
        let bindings = self
            .weights
            .values()
            .map(Linear::weight_only_binding)
            .collect();
        let mut executor = LinearExecutor::new(policy, bindings, 128, self.pool.clone())
            .map_err(|error| error.to_string())?;
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            // A device that hands back the numbers of an earlier call makes
            // the whole rollout wrong from that projection on (TODO-044), and
            // the host-driven group path has no per-projection repair of its
            // own. The strict path cross-checks every projection instead.
            executor.enable_device_check();
        }
        policy.trace(
            "iris.dit.projections",
            if executor.uses_vulkan() {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            0,
        );
        Ok(executor)
    }

    fn project(
        &self,
        ex: &mut Executor<'a>,
        name: &str,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        project(ex, &self.weights[name], input)
    }

    pub fn context(&self, ex: &mut Executor<'a>, text: &[f32]) -> Result<Vec<Kv>, String> {
        // UMT5 zeros its padding rows. Cross-attention still sees one key
        // per row, but all padding projections can share the same computation.
        let (text, rows) = compact_padding(text, TEXT);
        let mut hidden = self.project(ex, "text_embedding.0", &text)?;
        gelu_inplace(&mut hidden);
        let hidden = self.project(ex, "text_embedding.2", &hidden)?;
        #[cfg(feature = "parity-trace")]
        if crate::parity_trace::enabled("iris.dit.text") {
            trace(
                "iris.dit.text",
                &[512, DIM],
                &expand_rows(&hidden, &rows, DIM),
            );
        }
        (0..LAYERS)
            .map(|layer| {
                let p = format!("blocks.{layer}.cross_attn");
                let key = self.project(ex, &format!("{p}.k"), &hidden)?;
                Ok(Kv {
                    key: expand_rows(&self.rms(&p, "norm_k", &key)?, &rows, DIM),
                    value: expand_rows(&self.project(ex, &format!("{p}.v"), &hidden)?, &rows, DIM),
                })
            })
            .collect()
    }

    pub fn action(&self, ex: &mut Executor<'a>, keys: u8, grid: Grid) -> Result<Vec<f32>, String> {
        // The control map is spatially constant, and the first convolution has
        // no padding or overlap. Evaluate one unshuffled patch before broadcasting.
        let input = (0..8)
            .flat_map(|id| std::iter::repeat_n(f32::from((keys >> id) & 1), 4 * 16 * 16 * 4))
            .collect::<Vec<_>>();
        let output = self.project(ex, "act_control_adapter.conv", &input)?;
        let area = grid.area();
        let mut hidden = Vec::with_capacity(DIM * area);
        for value in output {
            hidden.extend(std::iter::repeat_n(value, area));
        }
        let mut residual = self.stages[0].run(&self.pool, &hidden, grid.height, grid.width)?;
        residual.iter_mut().for_each(|value| *value = value.max(0.));
        let residual = self.stages[1].run(&self.pool, &residual, grid.height, grid.width)?;
        let mut rows = vec![0.; hidden.len()];
        for (idx, row) in rows.chunks_exact_mut(DIM).enumerate() {
            for (channel, value) in row.iter_mut().enumerate() {
                let offset = channel * area + idx;
                *value = hidden[offset] + residual[offset];
            }
        }
        trace("iris.action", &[area, DIM], &rows);
        Ok(rows)
    }

    pub fn time(&self, ex: &mut Executor<'a>, timestep: f32) -> Result<Time, String> {
        let angles = (0..FREQ / 2)
            .map(|i| timestep as f64 * 10000_f64.powf(-(i as f64) / (FREQ / 2) as f64))
            .collect::<Vec<_>>();
        let sinusoid = angles
            .iter()
            .map(|x| x.cos() as f32)
            .chain(angles.iter().map(|x| x.sin() as f32))
            .collect::<Vec<_>>();
        let mut hidden = self.project(ex, "time_embedding.0", &sinusoid)?;
        silu_inplace(&mut hidden);
        let embedding = self.project(ex, "time_embedding.2", &hidden)?;
        let mut activated = embedding.clone();
        silu_inplace(&mut activated);
        let modulation = self.project(ex, "time_projection.1", &activated)?;
        Ok(Time {
            embedding,
            modulation,
        })
    }

    pub fn references(
        &self,
        ex: &mut Executor<'a>,
        latents: &[Option<Vec<f32>>],
        grid: Grid,
    ) -> Result<Vec<f32>, String> {
        let mut tokens = Vec::new();
        for latent in latents {
            if let Some(latent) = latent {
                let packed = patchify(latent, grid);
                tokens.extend(self.project(ex, "patch_embedding", &packed)?);
            } else {
                tokens.resize(tokens.len() + grid.area() * DIM, 0.);
            }
        }
        trace("iris.references", &[tokens.len() / DIM, DIM], &tokens);
        Ok(tokens)
    }

    fn rms(&self, prefix: &str, norm: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        rms_norm_rows(
            x,
            x.len() / DIM,
            &self.small[&format!("{prefix}.{norm}.weight")],
            EPS,
        )
    }

    pub fn forward(
        &self,
        ex: &mut Executor<'a>,
        cache: &mut [LayerCache],
        input: Forward<'_>,
    ) -> Result<Vec<f32>, String> {
        let Forward {
            latents,
            refs,
            grid,
            reference_grid,
            action,
            time,
            clean_time,
            context,
            commit,
            output,
        } = input;
        let rgb_tokens = latents.len() / PATCH;
        let video_count = rgb_tokens / grid.area();
        let ref_rows = refs.len() / DIM;
        let mut rows = refs.to_vec();
        let patched = self.project(ex, "patch_embedding", &patchify(latents, grid))?;
        rows.extend(
            patched
                .iter()
                .zip(action.iter().cycle())
                .map(|(a, b)| a + b),
        );
        trace("iris.dit.input", &[rows.len() / DIM, DIM], &rows);

        let old_frames = cache[0].video.key.len() / (grid.area() * DIM);
        let history = old_frames.min(WINDOW - video_count);
        let recent = Rope::video(grid, 0..history + video_count);
        let refs_rope = Rope::references(reference_grid, ref_rows / reference_grid.area());
        let identity = vec![1.; DIM];
        for (layer, layer_cache) in cache.iter_mut().enumerate() {
            let p = format!("blocks.{layer}");
            let norm = layer_norm_rows(&rows, rows.len() / DIM, Some(&identity), None, EPS)?;
            let block_mod = &self.small[&format!("{p}.modulation")];
            let mods = |i| -> &[f32] {
                if i < ref_rows {
                    &clean_time.modulation
                } else {
                    &time.modulation
                }
            };
            let mut modulated = norm;
            modulate(&mut modulated, mods, block_mod, 0);
            let self_attn = format!("{p}.self_attn");
            let q = self.project(ex, &format!("{self_attn}.q"), &modulated)?;
            let k = self.project(ex, &format!("{self_attn}.k"), &modulated)?;
            let v = self.project(ex, &format!("{self_attn}.v"), &modulated)?;
            let mut q = self.rms(&self_attn, "norm_q", &q)?;
            let mut k = self.rms(&self_attn, "norm_k", &k)?;
            let (query_ref, query_video) = q.split_at_mut(ref_rows * DIM);
            let (key_ref, key_video) = k.split_at_mut(ref_rows * DIM);
            let (value_ref, value_video) = v.split_at(ref_rows * DIM);
            refs_rope.apply(query_ref, 0);
            refs_rope.apply(key_ref, 0);
            recent.apply(query_video, history * grid.area());

            let limit = history * grid.area() * DIM;
            let history_at = layer_cache.video.key.len() - limit;
            let mut visible_keys = layer_cache.video.key[history_at..].to_vec();
            visible_keys.extend_from_slice(key_video);
            recent.apply(&mut visible_keys, 0);
            let mut keys = if ref_rows == 0 {
                layer_cache.reference.key.clone()
            } else {
                key_ref.to_vec()
            };
            let mut values = if ref_rows == 0 {
                layer_cache.reference.value.clone()
            } else {
                value_ref.to_vec()
            };
            keys.extend(visible_keys);
            values.extend_from_slice(&layer_cache.video.value[history_at..]);
            values.extend_from_slice(value_video);

            let attn = attention(&q, &keys, &values)?;
            if commit {
                if ref_rows != 0 {
                    layer_cache.reference.key = key_ref.to_vec();
                    layer_cache.reference.value = value_ref.to_vec();
                }
                layer_cache.video.key.drain(..history_at);
                layer_cache.video.value.drain(..history_at);
                layer_cache.video.key.extend_from_slice(key_video);
                layer_cache.video.value.extend_from_slice(value_video);
            }
            let delta = self.project(ex, &format!("{self_attn}.o"), &attn)?;
            gated_add(&mut rows, &delta, mods, block_mod, 2);

            let cross = format!("{p}.cross_attn");
            let video = &mut rows[ref_rows * DIM..];
            let norm = layer_norm_rows(
                video,
                rgb_tokens,
                Some(&self.small[&format!("{p}.norm3.weight")]),
                Some(&self.small[&format!("{p}.norm3.bias")]),
                EPS,
            )?;
            let q = self.project(ex, &format!("{cross}.q"), &norm)?;
            let q = self.rms(&cross, "norm_q", &q)?;
            let attn = attention(&q, &context[layer].key, &context[layer].value)?;
            let delta = self.project(ex, &format!("{cross}.o"), &attn)?;
            video.iter_mut().zip(delta).for_each(|(x, y)| *x += y);

            let mut norm = layer_norm_rows(&rows, rows.len() / DIM, Some(&identity), None, EPS)?;
            modulate(&mut norm, mods, block_mod, 3);
            let mut hidden = self.project(ex, &format!("{p}.ffn.0"), &norm)?;
            gelu_inplace(&mut hidden);
            let delta = self.project(ex, &format!("{p}.ffn.2"), &hidden)?;
            gated_add(&mut rows, &delta, mods, block_mod, 5);
            if matches!(layer, 0 | 14 | 29) {
                trace(
                    &format!("iris.dit.layer.{layer}"),
                    &[rows.len() / DIM, DIM],
                    &rows,
                );
            }
        }
        if !output {
            return Ok(Vec::new());
        }
        let mut norm = layer_norm_rows(
            &rows[ref_rows * DIM..],
            rgb_tokens,
            Some(&identity),
            None,
            EPS,
        )?;
        let head_mod = &self.small["head.modulation"];
        modulate(&mut norm, |_| &time.embedding, head_mod, 0);
        let output = self.project(ex, "head.head", &norm)?;
        Ok(unpatchify(&output, grid))
    }
}

pub(super) fn project<'a>(
    ex: &mut Executor<'a>,
    weight: &Linear<'a>,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    let mut output = Vec::with_capacity(input.len() / weight.n_in() * weight.n_out());
    for chunk in input.chunks(ex.max_rows() * weight.n_in()) {
        let [part] = Linear::forward_group([weight], ex, chunk, chunk.len() / weight.n_in())?;
        output.extend(part);
    }
    Ok(output)
}

fn compact_padding(input: &[f32], width: usize) -> (Vec<f32>, Vec<usize>) {
    let mut packed = Vec::new();
    let mut padding = None;
    let rows = input
        .chunks_exact(width)
        .map(|row| {
            let next = packed.len() / width;
            if row.iter().all(|&value| value == 0.) {
                if let Some(padding) = padding {
                    return padding;
                }
                padding = Some(next);
            }
            packed.extend_from_slice(row);
            next
        })
        .collect();
    (packed, rows)
}

fn expand_rows(input: &[f32], rows: &[usize], width: usize) -> Vec<f32> {
    rows.iter()
        .flat_map(|&row| input[row * width..(row + 1) * width].iter().copied())
        .collect()
}

fn modulate<'a>(rows: &mut [f32], m: impl Fn(usize) -> &'a [f32], bias: &[f32], idx: usize) {
    for (i, row) in rows.chunks_exact_mut(DIM).enumerate() {
        let m = m(i);
        for (j, x) in row.iter_mut().enumerate() {
            let shift = bias[idx * DIM + j] + m[(idx * DIM + j) % m.len()];
            let scale = bias[(idx + 1) * DIM + j] + m[((idx + 1) * DIM + j) % m.len()];
            *x = *x * (1. + scale) + shift;
        }
    }
}

fn gated_add<'a>(
    rows: &mut [f32],
    delta: &[f32],
    m: impl Fn(usize) -> &'a [f32],
    bias: &[f32],
    gate: usize,
) {
    for (i, (row, delta)) in rows
        .chunks_exact_mut(DIM)
        .zip(delta.chunks_exact(DIM))
        .enumerate()
    {
        let gate = gate * DIM;
        let m = m(i);
        for j in 0..DIM {
            row[j] += (bias[gate + j] + m[gate + j]) * delta[j];
        }
    }
}

fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Result<Vec<f32>, String> {
    attention_online(
        q,
        k,
        v,
        AttentionSpec {
            query_tokens: q.len() / DIM,
            key_tokens: k.len() / DIM,
            query_heads: HEADS,
            key_value_heads: HEADS,
            head_dim: HEAD,
            causal: false,
            scale: 1. / (HEAD as f32).sqrt(),
        },
    )
}

pub(super) struct Time {
    embedding: Vec<f32>,
    modulation: Vec<f32>,
}

#[derive(Default)]
pub(super) struct Kv {
    key: Vec<f32>,
    value: Vec<f32>,
}

#[derive(Default)]
pub(super) struct LayerCache {
    reference: Kv,
    video: Kv,
}

pub(super) fn cache() -> Vec<LayerCache> {
    (0..LAYERS).map(|_| LayerCache::default()).collect()
}

#[derive(Clone, Copy)]
pub(super) struct Forward<'a> {
    pub latents: &'a [f32],
    pub refs: &'a [f32],
    pub grid: Grid,
    pub reference_grid: Grid,
    pub action: &'a [f32],
    pub time: &'a Time,
    pub clean_time: &'a Time,
    pub context: &'a [Kv],
    pub commit: bool,
    pub output: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub height: usize,
    pub width: usize,
}

impl Grid {
    pub fn area(self) -> usize {
        self.height * self.width
    }
}

struct Rope(Vec<[(f64, f64); HEAD / 2]>);

impl Rope {
    fn video(grid: Grid, frames: std::ops::Range<usize>) -> Self {
        Self::new(grid, frames.map(|frame| frame as isize))
    }

    fn references(grid: Grid, slots: usize) -> Self {
        let stride = grid.area().max(256) as isize;
        Self::new(grid, (1..=slots as isize).rev().map(|slot| -slot * stride))
    }

    fn new(grid: Grid, positions: impl Iterator<Item = isize>) -> Self {
        let frequencies = |position: isize, pairs: usize| {
            (0..pairs).map(move |i| {
                (position as f64 * 10000_f64.powf(-(i as f64) / pairs as f64)).sin_cos()
            })
        };
        let spatial = (0..grid.area())
            .map(|i| {
                frequencies((i / grid.width) as isize, 21)
                    .chain(frequencies((i % grid.width) as isize, 21))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut entries = Vec::new();
        for t in positions {
            let temporal = frequencies(t, 22).collect::<Vec<_>>();
            for hw in &spatial {
                let mut row = [(0., 0.); HEAD / 2];
                row[..22].copy_from_slice(&temporal);
                row[22..].copy_from_slice(hw);
                entries.push(row);
            }
        }
        Self(entries)
    }

    fn apply(&self, values: &mut [f32], start: usize) {
        let rows = values.len() / DIM;
        // A short frequency table would leave the trailing rows unrotated, so
        // the mismatch has to fail instead of changing the result silently.
        assert!(
            start + rows <= self.0.len(),
            "Iris RoPE needs {start} + {rows} positions, the table has {}",
            self.0.len()
        );
        for (row, freqs) in values.chunks_exact_mut(DIM).zip(&self.0[start..]) {
            for head in row.chunks_exact_mut(HEAD) {
                for (xy, &(sin, cos)) in head.chunks_exact_mut(2).zip(freqs) {
                    let x = f64::from(xy[0]);
                    let y = f64::from(xy[1]);
                    xy[0] = (x * cos - y * sin) as f32;
                    xy[1] = (y * cos + x * sin) as f32;
                }
            }
        }
    }
}

fn patchify(input: &[f32], grid: Grid) -> Vec<f32> {
    let width = grid.width * 2;
    let plane = grid.area() * 4;
    let mut output = Vec::with_capacity(input.len());
    for frame in input.chunks_exact(CHANNELS * plane) {
        for y in 0..grid.height {
            for x in 0..grid.width {
                for channel in frame.chunks_exact(plane) {
                    let base = 2 * (y * width + x);
                    output.extend(&channel[base..base + 2]);
                    output.extend(&channel[base + width..base + width + 2]);
                }
            }
        }
    }
    output
}

fn unpatchify(input: &[f32], grid: Grid) -> Vec<f32> {
    let width = grid.width * 2;
    let plane = grid.area() * 4;
    let mut output = vec![0.; input.len()];
    for (i, patch) in input.chunks_exact(PATCH).enumerate() {
        let frame = i / grid.area();
        let y = i / grid.width % grid.height;
        let x = i % grid.width;
        for (j, pixel) in patch.chunks_exact(CHANNELS).enumerate() {
            let offset = (2 * y + j / 2) * width + 2 * x + j % 2;
            for (c, &value) in pixel.iter().enumerate() {
                output[(frame * CHANNELS + c) * plane + offset] = value;
            }
        }
    }
    output
}

const _: () = assert!(FRAMES < WINDOW);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_context_preserves_padding_multiplicity_and_positions() {
        let original = [0., 0., 1., 2., 0., 0., 0., 4., 0., 0.];
        let (unique, indices) = compact_padding(&original, 2);
        assert_eq!(unique, [0., 0., 1., 2., 0., 4.]);
        assert_eq!(expand_rows(&unique, &indices, 2), original);
    }

    #[test]
    fn patch_input_and_output_follow_wan_axis_order() {
        let grid = Grid {
            height: 1,
            width: 1,
        };
        let x = (0..PATCH).map(|v| v as f32).collect::<Vec<_>>();
        assert_eq!(patchify(&x, grid), x);
        let y = unpatchify(&x, grid);
        assert_eq!(&y[..8], &[0., 48., 96., 144., 1., 49., 97., 145.]);
    }

    #[test]
    fn shifted_video_positions_share_the_reference_axis_split() {
        let grid = Grid {
            height: 1,
            width: 1,
        };
        let rope = Rope::video(grid, 0..2);
        let mut q = vec![0.; DIM];
        q[0] = 1.;
        q[44] = 1.;
        rope.apply(&mut q, 1);
        assert!((q[0] - 1f32.cos()).abs() < 1e-6);
        assert!((q[1] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(&q[44..46], &[1., 0.]);
        let refs = Rope::references(grid, 5);
        refs.apply(&mut q, 4);
        assert!((q[0] - (-255f32).cos()).abs() < 1e-6);
    }
}
