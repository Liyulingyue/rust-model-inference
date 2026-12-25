use super::math::{bf16, floats, for_each_chunk_mut, round, Attention, Projection};
use super::{trace, LATENT, LATENT_CHANNELS, TIMESTEPS};
use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::core::tensor::TensorSource;
use crate::ops::{dot_f32, gelu_erf_inplace, rms_norm_inplace, sum_f32, sum_sq_centered_f32};
use crate::ComputePool;

pub(super) const WIDTH: usize = 2560;
pub(super) const FF: usize = 10240;
pub(super) const BLOCKS: usize = 50;
pub(super) const TIME_WIDTH: usize = 512;
pub(super) const PATCH_SIDE: usize = 2;
const SPATIAL_AXIS_DIM: usize = 48;
pub(super) const AXES_DIMS: [usize; 3] = [32, SPATIAL_AXIS_DIM, SPATIAL_AXIS_DIM];
const HEAD_DIM: usize = AXES_DIMS[0] + AXES_DIMS[1] + AXES_DIMS[2];
const HEADS: usize = WIDTH / HEAD_DIM;
const GRID: usize = LATENT / PATCH_SIDE;
pub(super) const TOKENS: usize = GRID * GRID;
const PATCH_AREA: usize = PATCH_SIDE * PATCH_SIDE;
const PATCH_WIDTH: usize = LATENT_CHANNELS * PATCH_AREA;

struct Block<'a> {
    q: Projection<'a>,
    k: Projection<'a>,
    v: Projection<'a>,
    attention_out: Projection<'a>,
    up: Projection<'a>,
    down: Projection<'a>,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    modulation: Vec<f32>,
    xattn_bias: Vec<f32>,
}

pub(super) struct Dit<'a> {
    input: Projection<'a>,
    blocks: Vec<Block<'a>>,
    time: Vec<f32>,
    out_mod_weights: Vec<f32>,
    out_mod_bias: Vec<f32>,
    output: Projection<'a>,
}

impl<'a> Dit<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let linear = |name: &str, input, output, bias| {
            Projection::load(source, name, &[input], output, bias)
        };
        let mut blocks = Vec::with_capacity(BLOCKS);
        for i in 0..BLOCKS {
            let prefix = format!("visual_transformer_blocks.{i}");
            let attn = |name| format!("{prefix}.self_attention.{name}");
            let project = |name| linear(&attn(name), WIDTH as u64, WIDTH, true);
            blocks.push(Block {
                q: project("to_query")?,
                k: project("to_key")?,
                v: project("to_value")?,
                attention_out: project("out_layer")?,
                up: linear(
                    &format!("{prefix}.feed_forward.in_layer"),
                    WIDTH as u64,
                    FF,
                    false,
                )?,
                down: linear(
                    &format!("{prefix}.feed_forward.out_layer"),
                    FF as u64,
                    WIDTH,
                    false,
                )?,
                query_norm: floats(source, &attn("query_norm.weight"), &[HEAD_DIM as u64])?,
                key_norm: floats(source, &attn("key_norm.weight"), &[HEAD_DIM as u64])?,
                modulation: floats(
                    source,
                    &format!("{prefix}.visual_modulation_table"),
                    &[(6 * WIDTH) as u64, TIMESTEPS.len() as u64],
                )?,
                xattn_bias: floats(
                    source,
                    &format!("{prefix}.xattn_bias_table"),
                    &[WIDTH as u64, TIMESTEPS.len() as u64],
                )?,
            });
        }
        let mut out_mod_weights = floats(
            source,
            "out_layer.modulation.out_layer.weight",
            &[TIME_WIDTH as u64, (2 * WIDTH) as u64],
        )?;
        let mut out_mod_bias = floats(
            source,
            "out_layer.modulation.out_layer.bias",
            &[(2 * WIDTH) as u64],
        )?;
        // The final modulation linear runs under BF16 autocast in Diffusers.
        round(&mut out_mod_weights);
        round(&mut out_mod_bias);
        Ok(Self {
            input: linear(
                "visual_embeddings.in_layer",
                PATCH_WIDTH as u64,
                WIDTH,
                true,
            )?,
            blocks,
            time: floats(
                source,
                "time_embed_table",
                &[TIME_WIDTH as u64, TIMESTEPS.len() as u64],
            )?,
            out_mod_weights,
            out_mod_bias,
            output: linear("out_layer.out_layer", WIDTH as u64, PATCH_WIDTH, true)?,
        })
    }

    pub(super) fn bindings(&self) -> Vec<LinearBinding<'_, 'a>> {
        let mut out = vec![self.input.binding(), self.output.binding()];
        for block in &self.blocks {
            out.extend(
                [
                    &block.q,
                    &block.k,
                    &block.v,
                    &block.attention_out,
                    &block.up,
                    &block.down,
                ]
                .map(Projection::binding),
            );
        }
        out
    }

    pub(super) fn forward(
        &self,
        latent: &[f32],
        step: usize,
        exec: &mut LinearExecutor<'_, 'a>,
        attention: &mut Attention<'_>,
        pool: &ComputePool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        let rope = rotary_table();
        let mut patches = pack(latent, LATENT);
        round(&mut patches);
        trace("dit.patches", None, &[TOKENS, PATCH_WIDTH], &patches);
        let mut x = self.input.forward(exec, &patches)?;
        trace("dit.embed", None, &[TOKENS, WIDTH], &x);
        let mut norm = vec![0.0; x.len()];
        let profile = std::env::var_os("RMI_KANDINSKY_PROFILE").is_some();
        let mut attention_time = std::time::Duration::ZERO;
        let mut host_time = [std::time::Duration::ZERO; 4];
        for (index, block) in self.blocks.iter().enumerate() {
            if cancelled() {
                return Err("Kandinsky ImageSR inference cancelled".into());
            }
            let m = &block.modulation[step * 6 * WIDTH..(step + 1) * 6 * WIDTH];
            let stage = profile.then(std::time::Instant::now);
            modulate(pool, &x, &mut norm, &m[..WIDTH], &m[WIDTH..2 * WIDTH]);
            if let Some(stage) = stage {
                host_time[0] += stage.elapsed();
            }
            let [mut q, mut k, v] =
                Projection::forward3([&block.q, &block.k, &block.v], exec, &norm)?;
            let stage = profile.then(std::time::Instant::now);
            rotate_heads(pool, &mut q, &block.query_norm, &rope);
            rotate_heads(pool, &mut k, &block.key_norm, &rope);
            if let Some(stage) = stage {
                host_time[1] += stage.elapsed();
            }
            if index == 0 {
                trace("dit.q", Some(index), &[TOKENS, HEADS, HEAD_DIM], &q);
            }
            let stage = profile.then(std::time::Instant::now);
            let attended = attention.run(&q, &k, &v, HEADS, HEAD_DIM)?;
            if let Some(stage) = stage {
                attention_time += stage.elapsed();
            }
            drop((q, k, v));
            let projected = block.attention_out.forward(exec, &attended)?;
            let stage = profile.then(std::time::Instant::now);
            gated_add(pool, &mut x, &projected, &m[2 * WIDTH..3 * WIDTH]);
            let bias = &block.xattn_bias[step * WIDTH..(step + 1) * WIDTH];
            for_each_chunk_mut(pool, &mut x, WIDTH, |_, row| {
                for (value, &b) in row.iter_mut().zip(bias) {
                    *value = bf16(*value + b);
                }
            });
            if let Some(stage) = stage {
                host_time[2] += stage.elapsed();
            }
            let stage = profile.then(std::time::Instant::now);
            modulate(
                pool,
                &x,
                &mut norm,
                &m[3 * WIDTH..4 * WIDTH],
                &m[4 * WIDTH..5 * WIDTH],
            );
            if let Some(stage) = stage {
                host_time[0] += stage.elapsed();
            }
            let mut hidden = block.up.forward(exec, &norm)?;
            let stage = profile.then(std::time::Instant::now);
            for_each_chunk_mut(pool, &mut hidden, 16 * 1024, |_, chunk| {
                gelu_erf_inplace(chunk);
            });
            for_each_chunk_mut(pool, &mut hidden, 16 * 1024, |_, chunk| {
                round(chunk);
            });
            if let Some(stage) = stage {
                host_time[3] += stage.elapsed();
            }
            let projected = block.down.forward(exec, &hidden)?;
            let stage = profile.then(std::time::Instant::now);
            gated_add(pool, &mut x, &projected, &m[5 * WIDTH..]);
            if let Some(stage) = stage {
                host_time[2] += stage.elapsed();
            }
            if index == 0 || index == BLOCKS / 2 - 1 || index == BLOCKS - 1 {
                trace("dit.block", Some(index), &[TOKENS, WIDTH], &x);
            }
        }
        let mut time = self.time[step * TIME_WIDTH..(step + 1) * TIME_WIDTH].to_vec();
        crate::ops::silu_inplace(&mut time);
        round(&mut time);
        let modulation: Vec<_> = self
            .out_mod_weights
            .chunks_exact(TIME_WIDTH)
            .zip(&self.out_mod_bias)
            .map(|(row, &bias)| bf16(dot_f32(row, &time, TIME_WIDTH) + bias))
            .collect();
        modulate(
            pool,
            &x,
            &mut norm,
            &modulation[..WIDTH],
            &modulation[WIDTH..],
        );
        if profile {
            eprintln!(
                "[KANDINSKY-PROFILE] dit attention {:.1}ms modulate {:.1}ms rotate {:.1}ms gated_bias {:.1}ms gelu_round {:.1}ms",
                attention_time.as_secs_f64() * 1000.0,
                host_time[0].as_secs_f64() * 1000.0,
                host_time[1].as_secs_f64() * 1000.0,
                host_time[2].as_secs_f64() * 1000.0,
                host_time[3].as_secs_f64() * 1000.0,
            );
        }
        Ok(unpack(&self.output.forward(exec, &norm)?, LATENT))
    }
}

fn modulate(pool: &ComputePool, input: &[f32], out: &mut [f32], shift: &[f32], scale: &[f32]) {
    for_each_chunk_mut(pool, out, WIDTH, |row, y| {
        let x = &input[row * WIDTH..(row + 1) * WIDTH];
        let mean = (sum_f32(x) / WIDTH as f64) as f32;
        let var = (sum_sq_centered_f32(x, mean) / WIDTH as f64) as f32;
        let inv = (var + 1e-5).sqrt().recip();
        for i in 0..WIDTH {
            y[i] = bf16((x[i] - mean) * inv * (1.0 + scale[i]) + shift[i]);
        }
    });
}

fn gated_add(pool: &ComputePool, target: &mut [f32], branch: &[f32], gate: &[f32]) {
    for_each_chunk_mut(pool, target, WIDTH, |row, a| {
        let b = &branch[row * WIDTH..(row + 1) * WIDTH];
        for i in 0..WIDTH {
            a[i] = bf16(a[i] + gate[i] * b[i]);
        }
    });
}

fn rotary_table() -> Vec<[(f32, f32); HEAD_DIM / 2]> {
    const SPATIAL_PAIRS: usize = SPATIAL_AXIS_DIM / 2;
    let axes: Vec<[(f32, f32); SPATIAL_PAIRS]> = (0..GRID)
        .map(|position| {
            std::array::from_fn(|i| {
                let frequency = (-10000.0f32.ln() * i as f32 / SPATIAL_PAIRS as f32).exp();
                (position as f32 * frequency).sin_cos()
            })
        })
        .collect();
    (0..TOKENS)
        .map(|token| {
            let (y, x) = (token / GRID, token % GRID);
            let mut angles = [(0.0, 1.0); HEAD_DIM / 2];
            let y_start = AXES_DIMS[0] / 2;
            let x_start = y_start + SPATIAL_PAIRS;
            angles[y_start..x_start].copy_from_slice(&axes[y]);
            angles[x_start..].copy_from_slice(&axes[x]);
            angles
        })
        .collect()
}

fn rotate_heads(
    pool: &ComputePool,
    input: &mut [f32],
    norm: &[f32],
    rope: &[[(f32, f32); HEAD_DIM / 2]],
) {
    for_each_chunk_mut(pool, input, WIDTH, |token, values| {
        let angles = &rope[token];
        for head in values.chunks_exact_mut(HEAD_DIM) {
            rms_norm_inplace(head, norm, f32::EPSILON);
            round(head);
            for (pair, &(sin, cos)) in head.chunks_exact_mut(2).zip(angles) {
                let (a, b) = (pair[0], pair[1]);
                pair[0] = bf16(cos * a - sin * b);
                pair[1] = bf16(sin * a + cos * b);
            }
        }
    });
}

fn pack(latent: &[f32], side: usize) -> Vec<f32> {
    let grid = side / PATCH_SIDE;
    let mut out = vec![0.0; latent.len()];
    for (token, patch) in out.chunks_exact_mut(PATCH_WIDTH).enumerate() {
        let (y, x) = (PATCH_SIDE * (token / grid), PATCH_SIDE * (token % grid));
        for (i, value) in patch.iter_mut().enumerate() {
            let (sub, c) = (i / LATENT_CHANNELS, i % LATENT_CHANNELS);
            *value = latent[(c * side + y + sub / PATCH_SIDE) * side + x + sub % PATCH_SIDE];
        }
    }
    out
}

fn unpack(patches: &[f32], side: usize) -> Vec<f32> {
    let grid = side / PATCH_SIDE;
    let mut out = vec![0.0; patches.len()];
    for (token, patch) in patches.chunks_exact(PATCH_WIDTH).enumerate() {
        let (y, x) = (PATCH_SIDE * (token / grid), PATCH_SIDE * (token % grid));
        for (i, &value) in patch.iter().enumerate() {
            let (c, sub) = (i / PATCH_AREA, i % PATCH_AREA);
            out[(c * side + y + sub / PATCH_SIDE) * side + x + sub % PATCH_SIDE] = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_and_output_use_different_patch_orders() {
        let latent: Vec<_> = (0..LATENT_CHANNELS * 16)
            .map(|index| index as f32)
            .collect();
        let patches = pack(&latent, 4);
        assert_eq!(&patches[..4], &[0.0, 16.0, 32.0, 48.0]);
        assert_eq!(patches[LATENT_CHANNELS], 1.0);
        assert_eq!(patches[PATCH_WIDTH], 2.0);
        let unpacked = unpack(&patches, 4);
        assert_eq!(&unpacked[..6], &[0.0, 16.0, 2.0, 18.0, 32.0, 48.0]);
    }
}
