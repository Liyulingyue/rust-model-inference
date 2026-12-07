use super::{trace, CHANNELS};
use crate::compute::{linear::LinearExecutor, ComputePolicy};
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use crate::ops::nn::{attention_online, load_float_values, rms_norm_rows, AttentionSpec, Linear};
use crate::ops::silu_inplace;
use image::RgbImage;
use std::collections::BTreeMap;
use std::sync::Arc;

const DIM: usize = 1536;
const HEAD: usize = 64;
const HEADS: usize = 24;
const KV_HEADS: usize = 3;
const KV_WIDTH: usize = KV_HEADS * HEAD;
const UPSAMPLE: usize = 4;
const SIDE: usize = 16;
const BACKBONE: usize = 20;
const REFINEMENT: usize = 2;
const CHUNK: usize = 3;

type Executor<'a> = LinearExecutor<'a, 'a>;

#[derive(Default)]
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(super) struct State {
    pending: Vec<f32>,
    backbone: [Cache; BACKBONE],
    refinement: [Cache; REFINEMENT],
    first: bool,
}

impl Default for State {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            backbone: Default::default(),
            refinement: Default::default(),
            first: true,
        }
    }
}

pub(super) struct Graph<'a> {
    linear: BTreeMap<String, Linear<'a>>,
    norm: BTreeMap<String, Vec<f32>>,
}

impl<'a> Graph<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let mut linear = BTreeMap::new();
        let mut norm = BTreeMap::new();
        let mut add = |name: &str, input, output, bias: bool| -> Result<(), String> {
            let prefix = format!("iris.fantasy.{name}");
            let bias = bias.then(|| format!("{prefix}.bias"));
            let layer = Linear::from_source(
                source,
                &format!("{prefix}.weight"),
                bias.as_deref(),
                input,
                output,
            )?;
            linear.insert(name.to_owned(), layer);
            Ok(())
        };
        let mut add_norm = |name: &str, dim| -> Result<(), String> {
            let weight = load_float_values(source, &format!("iris.fantasy.{name}.weight"), &[dim])?;
            norm.insert(name.to_owned(), weight);
            Ok(())
        };
        add("latent_proj", CHANNELS, DIM, true)?;
        add("temporal_up", DIM, UPSAMPLE * DIM, true)?;
        add("spatial_head.fc1", DIM, 4 * DIM, false)?;
        add("spatial_head.fc2", 4 * DIM, 3 * SIDE * SIDE, true)?;
        for (stack, depth) in [("backbone", BACKBONE), ("refinement", REFINEMENT)] {
            add_norm(&format!("{stack}.norm"), DIM as u64)?;
            for layer in 0..depth {
                let p = format!("{stack}.blocks.{layer}");
                for (name, input, output) in [
                    ("attn.q_proj", DIM, DIM),
                    ("attn.k_proj", DIM, KV_WIDTH),
                    ("attn.v_proj", DIM, KV_WIDTH),
                    ("attn.out_proj", DIM, DIM),
                    ("mlp.gate", DIM, 4 * DIM),
                    ("mlp.up", DIM, 4 * DIM),
                    ("mlp.down", 4 * DIM, DIM),
                ] {
                    add(&format!("{p}.{name}"), input, output, false)?;
                }
                for (name, dim) in [
                    ("attn_norm", DIM),
                    ("mlp_norm", DIM),
                    ("attn.q_norm", HEAD),
                    ("attn.k_norm", HEAD),
                    ("attn.v_norm", HEAD),
                ] {
                    add_norm(&format!("{p}.{name}"), dim as u64)?;
                }
            }
        }
        Ok(Self { linear, norm })
    }

    pub fn executor(
        &'a self,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
    ) -> Result<Executor<'a>, String> {
        LinearExecutor::new(
            policy,
            self.linear.values().map(Linear::binding).collect(),
            128,
            pool,
        )
        .map_err(|error| error.to_string())
    }

    fn project(
        &self,
        ex: &mut Executor<'a>,
        name: &str,
        input: &[f32],
    ) -> Result<Vec<f32>, String> {
        super::dit::project(ex, &self.linear[name], input)
    }

    fn normalize(&self, name: &str, rows: &[f32]) -> Result<Vec<f32>, String> {
        let weight = &self.norm[name];
        rms_norm_rows(rows, rows.len() / weight.len(), weight, 1e-6)
    }

    fn transform(
        &self,
        ex: &mut Executor<'a>,
        stack: &str,
        cache: &mut [Cache],
        mut rows: Vec<f32>,
        hw: [usize; 2],
        keep_frames: usize,
    ) -> Result<Vec<f32>, String> {
        let area = hw[0] * hw[1];
        let frames = rows.len() / (DIM * area);
        let past = cache[0].keys.len() / (KV_WIDTH * area);
        let ropes = rope(hw, -(past as isize)..frames as isize);
        let past_rows = past * area;
        for (layer, cache) in cache.iter_mut().enumerate() {
            let p = format!("{stack}.blocks.{layer}");
            let hidden = self.normalize(&format!("{p}.attn_norm"), &rows)?;
            let attention = format!("{p}.attn");
            let projection = |ex: &mut Executor<'a>, name| {
                let values = self.project(ex, &format!("{attention}.{name}_proj"), &hidden)?;
                self.normalize(&format!("{attention}.{name}_norm"), &values)
            };
            let mut q = projection(ex, "q")?;
            let k = projection(ex, "k")?;
            let v = projection(ex, "v")?;
            cache.keys.extend(k);
            cache.values.extend(v);
            let mut keys = cache.keys.clone();
            rotate(&mut q, DIM, &ropes[past_rows..]);
            rotate(&mut keys, KV_WIDTH, &ropes);
            let attended = attention_online(
                &q,
                &keys,
                &cache.values,
                AttentionSpec {
                    query_tokens: frames * area,
                    key_tokens: (past + frames) * area,
                    query_heads: HEADS,
                    key_value_heads: KV_HEADS,
                    head_dim: HEAD,
                    causal: false,
                    scale: 0.125,
                },
            )?;
            let drop = (past + frames).saturating_sub(keep_frames) * area * KV_WIDTH;
            cache.keys.drain(..drop);
            cache.values.drain(..drop);
            let update = self.project(ex, &format!("{attention}.out_proj"), &attended)?;
            rows.iter_mut().zip(update).for_each(|(x, y)| *x += y);
            let hidden = self.normalize(&format!("{p}.mlp_norm"), &rows)?;
            let mut gate = self.project(ex, &format!("{p}.mlp.gate"), &hidden)?;
            let up = self.project(ex, &format!("{p}.mlp.up"), &hidden)?;
            silu_inplace(&mut gate);
            gate.iter_mut().zip(up).for_each(|(x, y)| *x *= y);
            let update = self.project(ex, &format!("{p}.mlp.down"), &gate)?;
            rows.iter_mut().zip(update).for_each(|(x, y)| *x += y);
        }
        self.normalize(&format!("{stack}.norm"), &rows)
    }

    pub fn decode(
        &self,
        ex: &mut Executor<'a>,
        state: &mut State,
        input: &[f32],
        hw: [usize; 2],
        final_chunk: bool,
        mut emit: impl FnMut(RgbImage) -> Result<(), String>,
    ) -> Result<(), String> {
        state.pending.extend_from_slice(input);
        let [height, width] = hw;
        let area = height * width;
        let chunk_values = CHUNK * area * CHANNELS;
        while state.pending.len() >= chunk_values || (final_chunk && !state.pending.is_empty()) {
            let take = state.pending.len().min(chunk_values);
            let frames = take / (area * CHANNELS);
            let pending = &state.pending[..take];
            let mut rows = Vec::with_capacity(pending.len());
            for frame in pending.chunks_exact(area * CHANNELS) {
                for pixel in 0..area {
                    rows.extend(frame.chunks_exact(area).map(|channel| channel[pixel]));
                }
            }
            state.pending.drain(..take);
            let hidden = self.project(ex, "latent_proj", &rows)?;
            let backbone = self.transform(ex, "backbone", &mut state.backbone, hidden, hw, 1)?;
            let expanded = self.project(ex, "temporal_up", &backbone)?;
            let mut rows = Vec::new();
            for (idx, latent) in expanded.chunks_exact(area * UPSAMPLE * DIM).enumerate() {
                let first = if state.first && idx == 0 {
                    UPSAMPLE - 1
                } else {
                    0
                };
                for slot in first..UPSAMPLE {
                    for pixel in latent.chunks_exact(UPSAMPLE * DIM) {
                        rows.extend_from_slice(&pixel[slot * DIM..(slot + 1) * DIM]);
                    }
                }
            }
            state.first = false;
            let output =
                self.transform(ex, "refinement", &mut state.refinement, rows, hw, UPSAMPLE)?;
            let mut hidden = self.project(ex, "spatial_head.fc1", &output)?;
            silu_inplace(&mut hidden);
            let pixels = self.project(ex, "spatial_head.fc2", &hidden)?;
            let wide = width * SIDE;
            let high = height * SIDE;
            let pixel_rows = 3 * SIDE * SIDE;
            debug_assert_eq!(
                pixels.len() / (area * pixel_rows),
                output.len() / (area * DIM)
            );
            debug_assert!(frames <= CHUNK);
            for patches in pixels.chunks_exact(area * pixel_rows) {
                let mut rgb = vec![0.; high * wide * 3];
                for (token, patch) in patches.chunks_exact(pixel_rows).enumerate() {
                    let base_y = token / width * SIDE;
                    let base_x = token % width * SIDE;
                    for dy in 0..SIDE {
                        for dx in 0..SIDE {
                            let index = ((base_y + dy) * wide + base_x + dx) * 3;
                            for c in 0..3 {
                                let value = patch[(c * SIDE + dy) * SIDE + dx];
                                rgb[index + c] = value.clamp(-1., 1.) * 0.5 + 0.5;
                            }
                        }
                    }
                }
                trace("iris.rgb", &[high, wide, 3], &rgb);
                let bytes = rgb.into_iter().map(|x| (x * 255.) as u8).collect();
                let frame = RgbImage::from_raw(wide as u32, high as u32, bytes)
                    .ok_or("Invalid FantasyDecoder frame")?;
                emit(frame)?;
            }
        }
        Ok(())
    }
}

fn rope([height, width]: [usize; 2], times: std::ops::Range<isize>) -> Vec<[(f32, f32); HEAD / 2]> {
    let mut frequencies = Vec::new();
    for time in times {
        for y in 0..height {
            for x in 0..width {
                let axis = |position: f32, pairs| {
                    (0..pairs).map(move |freq| {
                        (position / 10000_f32.powf(freq as f32 / pairs as f32)).sin_cos()
                    })
                };
                let mut row = [(0., 0.); HEAD / 2];
                for (dst, pair) in row.iter_mut().zip(
                    axis(time as f32, 8)
                        .chain(axis(y as f32, 12))
                        .chain(axis(x as f32, 12)),
                ) {
                    *dst = pair;
                }
                frequencies.push(row);
            }
        }
    }
    frequencies
}

fn rotate(rows: &mut [f32], width: usize, rope: &[[(f32, f32); HEAD / 2]]) {
    // A short frequency table would leave the trailing rows unrotated, so the
    // mismatch has to fail instead of changing the result silently.
    assert!(
        rows.len() / width <= rope.len(),
        "Iris Fantasy RoPE needs {} rows, the table has {}",
        rows.len() / width,
        rope.len()
    );
    for (row, frequencies) in rows.chunks_exact_mut(width).zip(rope) {
        for head in row.chunks_exact_mut(HEAD) {
            for (xy, &(sin, cos)) in head.chunks_exact_mut(2).zip(frequencies) {
                let [x, y] = [xy[0], xy[1]];
                xy[0] = x * cos - y * sin;
                xy[1] = y * cos + x * sin;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fantasy_rope_rebases_the_cache_and_keeps_axes_independent() {
        let freqs = rope([1, 2], -1..1);
        let mut rows = vec![0.; 4 * KV_WIDTH];
        for row in rows.chunks_exact_mut(KV_WIDTH) {
            row[0] = 1.;
            row[40] = 1.;
        }
        rotate(&mut rows, KV_WIDTH, &freqs);
        assert!((rows[1] - (-1f32).sin()).abs() < 1e-6);
        assert_eq!(&rows[40..42], &[1., 0.]);
        assert!((rows[KV_WIDTH + 41] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(&rows[2 * KV_WIDTH..2 * KV_WIDTH + 2], &[1., 0.]);
    }
}
