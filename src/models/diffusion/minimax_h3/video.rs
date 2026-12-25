//! H3 spatial/temporal VAE. Rows are [time, height, width, channels].
//! Tiling and temporal overlap are part of this checkpoint's pixel convention.
use super::{
    add, latent_affine, rms, split_qkv, trace,
    weights::{Graph, Run},
    Frames, Grid, Rotary,
};
use crate::{
    core::rng::TorchMt19937,
    ops::{
        nn::{attention_online_pooled, group_norm_ncthw, AttentionSpec},
        silu_inplace,
    },
};
use rayon::prelude::*;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const TILE: usize = 16; // 256 pixels
const OVERLAP: usize = 4;

fn origins(size: usize) -> Vec<usize> {
    if size <= TILE {
        return vec![0];
    }
    let gaps = (size - TILE).div_ceil(TILE - OVERLAP);
    let slack = TILE + (TILE - OVERLAP) * gaps - size;
    (0..=gaps)
        .map(|i| i * (TILE - OVERLAP - slack / gaps) - i.min(slack % gaps))
        .collect()
}

fn blend(row: &mut [f32], older: &[f32], at: usize, n: usize) {
    let w = at as f32 / n as f32;
    for (b, a) in row.iter_mut().zip(older) {
        *b = *a * (1. - w) + *b * w;
    }
}

/// The top and left neighbours used for blending are the *raw* tiles.
/// Retain only a single row of these, even for large input frames.
fn tiled(
    grid: Grid,
    channels: usize,
    scale: usize,
    mut tile: impl FnMut(usize, usize, usize, usize) -> Result<Vec<f32>, String>,
) -> Result<Vec<f32>, String> {
    let ys = origins(grid.h / scale);
    let xs = origins(grid.w / scale);
    let h = grid.h.min(TILE * scale);
    let w = grid.w.min(TILE * scale);
    let mut out = vec![0.; grid.len() * channels];
    let mut above = vec![Vec::new(); xs.len()];
    let shape = Grid { t: grid.t, h, w };
    for (i, &top) in ys.iter().enumerate() {
        for (j, &left) in xs.iter().enumerate() {
            let values = tile(top, left, h / scale, w / scale)?;
            debug_assert_eq!(values.len(), shape.len() * channels);
            let y0 = top * scale;
            let x0 = left * scale;
            let ny = ys.get(i + 1).map_or(h, |next| next * scale - y0);
            let nx = xs.get(j + 1).map_or(w, |next| next * scale - x0);
            let dy = if i == 0 {
                0
            } else {
                ys[i - 1] * scale + h - y0
            };
            let dx = if j == 0 {
                0
            } else {
                xs[j - 1] * scale + w - x0
            };
            for t in 0..grid.t {
                for y in 0..ny {
                    let start = grid.index(t, y + y0, x0) * channels;
                    let dst = &mut out[start..start + nx * channels];
                    let src = shape.index(t, y, 0) * channels;
                    dst.copy_from_slice(&values[src..src + nx * channels]);
                    if y < dy {
                        let src = shape.index(t, h - dy + y, 0) * channels;
                        blend(dst, &above[j][src..src + nx * channels], y, dy);
                    }
                    for x in 0..dx.min(nx) {
                        let src = shape.index(t, y, w - dx + x) * channels;
                        blend(
                            &mut dst[x * channels..(x + 1) * channels],
                            &above[j - 1][src..src + channels],
                            x,
                            dx,
                        );
                    }
                }
            }
            above[j] = values;
        }
    }
    Ok(out)
}

fn residual(x: &mut [f32], delta: Vec<f32>, scale: &[f32]) {
    for ((a, b), s) in x.iter_mut().zip(delta).zip(scale.iter().cycle()) {
        *a += b * s;
    }
}

fn decode_tile(run: &mut Run, z: &[f32], grid: Grid) -> Result<Vec<f32>, String> {
    let g = run.g;
    let z = run.project("video.post_quant_conv", z)?;
    let mut x = run.project("video.decoder.x_embedder", &z)?;
    x.extend_from_slice(&g.vectors["video.decoder.register_tokens"]);
    x.resize(x.len() + 2048, 0.);
    let inv: [f32; 8] = std::array::from_fn(|j| 1. / 100f32.powf(j as f32 / 8.));
    let sizes = [grid.t, grid.h, grid.w];
    let rope = Rotary::new(grid.len() + 5, 24, |i, j| {
        if i >= grid.len() {
            return 0.;
        }
        let a = j / 8;
        let pos = 2. * ((grid.coords(i)[a] as f32 + 0.5) / sizes[a] as f32) - 1.;
        std::f32::consts::TAU * pos * inv[j % 8]
    });
    for i in 0..36 {
        let p = format!("video.decoder.transformer_blocks.{i}");
        let h = rms(&x, &g.vectors[&format!("{p}.norm1.weight")], 1e-5)?;
        let mut qkv = split_qkv(&run.project(&format!("{p}.attn.to_qkv"), &h)?, 64);
        for v in &mut qkv[..2] {
            *v = rms(v, &[1.; 64], 1e-5)?;
            rope.apply(v, 64);
        }
        // Use the same long unmasked attention path as the DiT. It checks
        // sampled GPU rows and distributes heads on the CPU.
        let h = attention_online_pooled(
            qkv,
            AttentionSpec {
                query_tokens: grid.len() + 5,
                key_tokens: grid.len() + 5,
                query_heads: 32,
                key_value_heads: 32,
                head_dim: 64,
                causal: false,
                scale: 0.125,
            },
            &g.pool,
        )?;
        residual(
            &mut x,
            run.project(&format!("{p}.attn.to_out"), &h)?,
            &g.vectors[&format!("{p}.scale1")],
        );
        let h = rms(&x, &g.vectors[&format!("{p}.norm2.weight")], 1e-5)?;
        let h = run.feed_forward(&format!("{p}.ff.w1"), &format!("{p}.ff.w2"), &h)?;
        residual(&mut x, h, &g.vectors[&format!("{p}.scale2")]);
        trace("h3.video.decoder", Some(i), &x)?;
    }
    x.truncate(grid.len() * 2048);
    let x = run.norm("video.decoder.norm_out", &x, 1e-5)?;
    let x = run.project("video.decoder.proj_out", &x)?;
    let pixels = Grid {
        t: grid.t * 4,
        h: grid.h * 16,
        w: grid.w * 16,
    };
    let mut out = vec![0.; pixels.len() * 3];
    for (i, patch) in x.as_chunks::<3072>().0.iter().enumerate() {
        let [t, y, x] = grid.coords(i);
        for (j, &value) in patch.iter().enumerate() {
            let pos = pixels.index(t * 4 + j / 256 % 4, y * 16 + j / 16 % 16, x * 16 + j % 16);
            out[pos * 3 + j / 1024] = value;
        }
    }
    Ok(out)
}

/// Every seven latent frames yield a 17-frame chunk and a 5-frame overlap.
pub(super) fn decode(g: &Graph, latents: &[f32], grid: Grid) -> Result<Frames, String> {
    if grid.t < 7 || !(grid.t - 2).is_multiple_of(5) || latents.len() != grid.len() * 24 {
        return Err("invalid MiniMax-H3 video latent grid".into());
    }
    let mut run = g.run_filtered("video.", 256, |name| {
        name.starts_with("video.decoder.") || name == "video.post_quant_conv"
    })?;
    run.enable_tiled_q8_0_weight_only();
    let pixels = Grid {
        t: 28,
        h: grid.h * 16,
        w: grid.w * 16,
    };
    let frame = pixels.h * pixels.w * 3;
    let mut rgb = Vec::new();
    let mut tail = Vec::new();
    let n = (grid.t - 2) / 5;
    for i in 0..n {
        let mut clip = tiled(pixels, 3, 16, |top, left, h, w| {
            let tile = Grid { t: 7, h, w };
            let mut z = Vec::with_capacity(tile.len() * 24);
            for t in 0..7 {
                for y in top..top + h {
                    let offset = grid.index(5 * i + t, y, left) * 24;
                    z.extend_from_slice(&latents[offset..offset + w * 24]);
                }
            }
            latent_affine(
                &mut z,
                &g.vectors["video.latents_mean"],
                &g.vectors["video.latents_std"],
                true,
            );
            decode_tile(&mut run, &z, tile)
        })?;
        for (j, old) in tail.chunks_exact(frame).enumerate() {
            blend(&mut clip[(j + 3) * frame..(j + 4) * frame], old, j, 5);
        }
        tail = clip.split_off(23 * frame);
        clip.truncate(20 * frame);
        if i + 1 == n {
            clip.extend_from_slice(&tail);
        }
        let frames = &mut clip[3 * frame..];
        if frames.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite H3 video output".into());
        }
        for (j, v) in frames.iter_mut().enumerate() {
            *v = (*v * STD[j % 3] + MEAN[j % 3]).clamp(0., 1.);
        }
        trace("h3.video.rgb", Some(i), frames)?;
        rgb.extend(frames.iter().map(|v| (v * 255.).round() as u8));
    }
    Ok(Frames {
        width: pixels.w,
        height: pixels.h,
        rgb,
    })
}

// GroupNorm is per frame, over channels and space. Keep time out of
// the reduction even for a multi-frame input.
fn norm(run: &Run, key: &str, x: &[f32], grid: Grid) -> Result<Vec<f32>, String> {
    let scale = &run.g.vectors[&format!("{key}.weight")];
    let bias = &run.g.vectors[&format!("{key}.bias")];
    let d = scale.len();
    let area = grid.h * grid.w;
    let mut y = Vec::with_capacity(x.len());
    let mut chw = vec![0.; area * d];
    for frame in x.chunks_exact(area * d) {
        for (pixel, channels) in frame.chunks_exact(d).enumerate() {
            for (c, v) in channels.iter().enumerate() {
                chw[c * area + pixel] = *v;
            }
        }
        let mut normalized = group_norm_ncthw(&chw, [d, 1, grid.h, grid.w], 32, scale, bias, 1e-6)?;
        silu_inplace(&mut normalized);
        for i in 0..area {
            y.extend((0..d).map(|c| normalized[c * area + i]));
        }
    }
    Ok(y)
}

fn reflect(i: usize, n: usize, pad: usize) -> usize {
    let j = i.abs_diff(pad);
    if j < n {
        j
    } else {
        2 * n - 2 - j
    }
}

// Temporal padding is causal zero padding. Spatial downsampling pads only
// at the bottom and right, ordinary 3x3 convolutions reflect on both sides.
fn conv(
    run: &mut Run,
    key: &str,
    x: &[f32],
    grid: Grid,
    stride: Option<usize>,
) -> Result<(Vec<f32>, Grid), String> {
    let d = x.len() / grid.len();
    let pad = usize::from(stride.is_none());
    let s = 2 - pad;
    let st = stride.unwrap_or(1);
    let shape = Grid {
        t: grid.t.div_ceil(st),
        h: grid.h / s,
        w: grid.w / s,
    };
    let mut out = Vec::with_capacity(shape.len() * run.g.matrices[key].n_out());
    for start in (0..shape.len()).step_by(256) {
        let rows = (shape.len() - start).min(256);
        let mut columns = vec![0.; rows * d * 27];
        columns
            .par_chunks_mut(d * 27)
            .enumerate()
            .for_each(|(i, row)| {
                let [t, y, x0] = shape.coords(i + start);
                for dt in 0..3 {
                    if t * st + dt < 2 {
                        continue;
                    }
                    for dy in 0..3 {
                        for dx in 0..3 {
                            let offset = grid.index(
                                t * st + dt - 2,
                                reflect(y * s + dy, grid.h, pad),
                                reflect(x0 * s + dx, grid.w, pad),
                            ) * d;
                            for (c, v) in x[offset..offset + d].iter().enumerate() {
                                row[c * 27 + dt * 9 + dy * 3 + dx] = *v;
                            }
                        }
                    }
                }
            });
        out.extend(run.project(key, &columns)?);
    }
    Ok((out, shape))
}

fn encode_tile(run: &mut Run, pixels: &[f32], grid: Grid) -> Result<Vec<f32>, String> {
    let (mut x, mut shape) = conv(run, "video.encoder.conv_in", pixels, grid, None)?;
    for i in 0..6 {
        let p = format!("video.encoder.down.{i}");
        for j in 0..2 {
            let b = format!("{p}.block.{j}");
            let mut h = norm(run, &format!("{b}.norm1"), &x, shape)?;
            h = conv(run, &format!("{b}.conv1"), &h, shape, None)?.0;
            h = norm(run, &format!("{b}.norm2"), &h, shape)?;
            h = conv(run, &format!("{b}.conv2"), &h, shape, None)?.0;
            if h.len() != x.len() {
                x = run.project(&format!("{b}.nin_shortcut"), &x)?;
            }
            add(&mut x, &h);
        }
        if i < 4 {
            let stride = [1, 2, 2, 1][i];
            (x, shape) = conv(
                run,
                &format!("{p}.downsample.conv"),
                &x,
                shape,
                Some(stride),
            )?;
        }
        trace("h3.video.encoder", Some(i), &x)?;
    }
    x = norm(run, "video.encoder.norm_out", &x, shape)?;
    x = conv(run, "video.encoder.conv_out", &x, shape, None)?.0;
    run.project("video.quant_conv", &x)
}

pub(super) fn encode(g: &Graph, frames: &Frames) -> Result<(Vec<f32>, Grid), String> {
    let pixels = frames.grid()?;
    if pixels.h % 32 != 0 || pixels.w % 32 != 0 {
        return Err("H3 video VAE needs dimensions divisible by 32".into());
    }
    let mut run = g.run_filtered("video.", 256, |name| {
        name.starts_with("video.encoder.") || name == "video.quant_conv"
    })?;
    let clip: usize = if pixels.t == 1 { 1 } else { 17 };
    let grid = Grid {
        t: clip.div_ceil(4),
        h: pixels.h / 16,
        w: pixels.w / 16,
    };
    let mut moments = Vec::new();
    for first in (0..pixels.t).step_by(clip) {
        let chunk = tiled(grid, 48, 1, |top, left, h, w| {
            let shape = Grid {
                t: clip,
                h: h * 16,
                w: w * 16,
            };
            let mut x = Vec::with_capacity(shape.len() * 3);
            for t in 0..clip {
                for y in 0..shape.h {
                    let start =
                        pixels.index((first + t).min(pixels.t - 1), top * 16 + y, left * 16) * 3;
                    for (j, &v) in frames.rgb[start..start + shape.w * 3].iter().enumerate() {
                        x.push((v as f32 / 255. - MEAN[j % 3]) / STD[j % 3]);
                    }
                }
            }
            encode_tile(&mut run, &x, shape)
        })?;
        moments.extend(chunk);
    }
    if clip > 1 {
        moments.truncate(moments.len() - 3 * grid.h * grid.w * 48);
    }
    let n = moments.len() / 48;
    let mut z = vec![0.; n * 24];
    let mut noise = vec![0.; z.len()];
    TorchMt19937::new(42).fill_normal_torch_cpu(&mut noise);
    for (i, row) in moments.as_chunks::<48>().0.iter().enumerate() {
        for c in 0..24 {
            let std = (0.5 * row[c + 24].clamp(-30., 20.)).exp();
            z[i * 24 + c] = half::f16::from_f32(row[c] + std * noise[c * n + i]).to_f32();
        }
    }
    latent_affine(
        &mut z,
        &g.vectors["video.latents_mean"],
        &g.vectors["video.latents_std"],
        false,
    );
    trace("h3.video.condition", None, &z)?;
    Ok((
        z,
        Grid {
            t: n / (grid.h * grid.w),
            ..grid
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spatial_stitch_uses_unblended_neighbours() {
        assert_eq!(origins(16), [0]);
        assert_eq!(origins(17), [0, 1]);
        assert_eq!(origins(35), [0, 9, 19]);
        let shape = Grid { t: 2, h: 24, w: 24 };
        let tile = tiled(shape, 1, 1, |top, left, h, w| {
            Ok(vec![(top + left) as f32; 2 * h * w])
        })
        .unwrap();
        // Top blend gives 12, then blend with the unmodified left tile (8).
        assert!((tile[shape.index(1, 12, 12)] - 10.).abs() < 1e-5);
        assert!((tile[shape.index(0, 23, 23)] - 16.).abs() < 1e-5);
    }
}
