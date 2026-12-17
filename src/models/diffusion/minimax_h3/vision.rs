//! Qwen3-VL ViT. A 2-frame group attends within itself, so even video
//! presentations can be processed one temporal patch at a time.
use super::{
    add, attention, split_qkv, trace,
    weights::{Graph, Run},
    Frames, Rotary,
};
use crate::ops::{gelu_erf_inplace, gelu_inplace};

pub(super) struct Features {
    pub h: usize,
    pub w: usize,
    pub merged: Vec<f32>,
    pub deep: [Vec<f32>; 3],
}

fn resize_grid(h: usize, w: usize, samples: usize) -> (usize, usize) {
    let (min, max, temporal) = if samples == 1 {
        (65536, 16777216, 1)
    } else {
        (
            4096,
            25165824,
            ((samples as f64 / 2.).round_ties_even() as usize) * 2,
        )
    };
    let size = h * w * temporal;
    let area = (samples * h * w) as f64;
    let resize = |d: usize| {
        if size < min {
            (d as f64 * (min as f64 / area).sqrt() / 32.).ceil() as usize * 32
        } else if size > max {
            ((d as f64 / (area / max as f64).sqrt() / 32.).floor() as usize).max(1) * 32
        } else {
            d
        }
    };
    (resize(h), resize(w))
}

// Tokens are grouped by 2x2 patch-merger neighbourhood, not raster order.
fn coords(i: usize, w: usize) -> [usize; 2] {
    [i / 4 / (w / 2) * 2 + i / 2 % 2, i / 4 % (w / 2) * 2 + i % 2]
}

pub(super) fn patches(
    frames: &Frames,
    indices: [usize; 2],
    samples: usize,
) -> Result<(Vec<f32>, usize, usize), String> {
    let shape = frames.grid()?;
    let (height, width) = resize_grid(shape.h, shape.w, samples);
    let frame = shape.h * shape.w * 3;
    let get = |index: usize| {
        let source = &frames.rgb[index * frame..(index + 1) * frame];
        crate::models::gemma4::vision::resize_bicubic_pillow(
            source, shape.w, shape.h, width, height,
        )
    };
    let first = get(indices[0])?;
    let second = (indices[1] != indices[0])
        .then(|| get(indices[1]))
        .transpose()?;
    let images = [&first, second.as_ref().unwrap_or(&first)];
    let (h, w) = (height / 16, width / 16);
    let mut tokens = Vec::with_capacity(h * w * 1536);
    for i in 0..h * w {
        let [y, x] = coords(i, w);
        for c in 0..3 {
            for image in images {
                for dy in 0..16 {
                    let start = ((y * 16 + dy) * width + x * 16) * 3 + c;
                    tokens.extend(
                        (0..16).map(|dx| (f32::from(image[start + dx * 3]) - 127.5) / 127.5),
                    );
                }
            }
        }
    }
    Ok((tokens, h, w))
}

fn position(g: &Graph, x: &mut [f32], h: usize, w: usize) -> Result<Rotary, String> {
    let table = g.matrices["vision.pos_embed"]
        .f32_weight()
        .ok_or("vision table must be F32")?;
    let along = |i: usize, n: usize| {
        // The processor uses a closed linspace. Build the upper half
        // from the far endpoint to limit error in the interpolation weights.
        let step = 47. / (n - 1) as f32;
        let u = if i < n / 2 {
            i as f32 * step
        } else {
            (-step).mul_add((n - 1 - i) as f32, 47.)
        };
        let j = u.floor() as usize;
        let alpha = u - j as f32;
        [(j, 1. - alpha), ((j + 1).min(47), alpha)]
    };
    for (i, row) in x.as_chunks_mut::<1152>().0.iter_mut().enumerate() {
        let [y, x] = coords(i, w);
        let mut pos = [0.; 1152];
        for (a, wy) in along(y, h) {
            for (b, wx) in along(x, w) {
                let base = (a * 48 + b) * 1152;
                for (v, &p) in pos.iter_mut().zip(&table[base..base + 1152]) {
                    *v += p * (wx * wy);
                }
            }
        }
        add(row, &pos);
    }
    let inv: [f32; 18] = std::array::from_fn(|j| 1. / 10000f32.powf(j as f32 / 18.));
    Ok(Rotary::new(h * w, 36, |i, j| {
        coords(i, w)[j / 18] as f32 * inv[j % 18]
    }))
}

fn merger(run: &mut Run, p: &str, x: &[f32]) -> Result<Vec<f32>, String> {
    // The final norm precedes reshaping. DeepStack normalizes the group.
    let x = run.norm(&format!("{p}.norm"), x, 1e-6)?;
    let mut x = run.project(&format!("{p}.linear_fc1"), &x)?;
    gelu_erf_inplace(&mut x);
    run.project(&format!("{p}.linear_fc2"), &x)
}

pub(super) fn encode(g: &Graph, patches: &[f32], h: usize, w: usize) -> Result<Features, String> {
    let mut run = g.run("vision.", 256)?;
    let mut x = run.project("vision.patch_embed.proj", patches)?;
    trace("h3.vision.patch", None, &x)?;
    let rope = position(g, &mut x, h, w)?;
    trace("h3.vision.input", None, &x)?;
    let mut deep = std::array::from_fn(|_| Vec::new());
    for i in 0..27 {
        let p = format!("vision.blocks.{i}");
        let y = run.norm(&format!("{p}.norm1"), &x, 1e-6)?;
        let mut qkv = split_qkv(&run.project(&format!("{p}.attn.qkv"), &y)?, 1152);
        for v in &mut qkv[..2] {
            rope.apply(v, 72);
        }
        let y = attention(qkv, 16, 16, 72, false)?;
        add(&mut x, &run.project(&format!("{p}.attn.proj"), &y)?);
        let y = run.norm(&format!("{p}.norm2"), &x, 1e-6)?;
        let mut y = run.project(&format!("{p}.mlp.linear_fc1"), &y)?;
        gelu_inplace(&mut y);
        add(&mut x, &run.project(&format!("{p}.mlp.linear_fc2"), &y)?);
        trace("h3.vision.block", Some(i), &x)?;
        if let Some(j) = [8, 16, 24].iter().position(|&layer| layer == i) {
            deep[j] = merger(&mut run, &format!("vision.deepstack_merger_list.{j}"), &x)?;
            trace("h3.vision.deep", Some(j), &deep[j])?;
        }
    }
    let merged = merger(&mut run, "vision.merger", &x)?;
    trace("h3.vision.merged", None, &merged)?;
    Ok(Features {
        h: h / 2,
        w: w / 2,
        merged,
        deep,
    })
}
