//! DAC encoder and BigVGAN decoder. Internally rows are [time, channels].
//! H3 packs stereo channel-major, so left and right never attend across channels.
use super::{
    add, latent_affine, split_qkv, trace,
    weights::{Graph, Run},
};
use crate::ops::{
    gelu_inplace,
    nn::{attention_online, AttentionSpec},
};
use rayon::prelude::*;

const HOP: usize = 800;

/// Match Ref2VA's default torchaudio Resample on the trimmed, native-rate
/// stereo track. Generate each fractional phase once and keep only its
/// nonzero Hann-windowed sinc taps. Zero padding preserves the signal origin.
pub(crate) fn resample_reference(input: Vec<f32>, rate: usize) -> Vec<f32> {
    const TARGET: usize = 32_000;
    if rate == TARGET {
        return input;
    }
    let (mut a, mut b) = (TARGET, rate);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let (up, down) = (TARGET / a, rate / a);
    let samples = input.as_chunks::<2>().0;
    let len = (samples.len() as u64 * up as u64).div_ceil(down as u64) as usize;
    let cutoff = 0.99 * (up as f64 / down as f64).min(1.);
    let radius = (6. / cutoff).ceil() as isize;
    let mut output = vec![0.; 2 * len];
    let mut taps = Vec::new();
    for phase in 0..up.min(len) {
        // The Torch kernel uses an F32 phase offset and F64 sample indices.
        let center = (phase as f32 / up as f32) as f64 * down as f64;
        let start = center.floor() as isize - radius;
        taps.clear();
        for i in start..=start + 2 * radius {
            let x = std::f64::consts::PI * ((i as f64 - center) * cutoff).clamp(-6., 6.);
            let sinc = if x == 0. { 1. } else { x.sin() / x };
            taps.push((sinc * (x / 12.).cos().powi(2) * cutoff) as f32);
        }
        for (block, n) in (phase..len).step_by(up).enumerate() {
            let first = (block * down) as isize + start;
            let skip = (-first).max(0) as usize;
            let offset = first.max(0) as usize;
            let mut row = [0_f32; 2];
            for (&w, sample) in taps[skip..].iter().zip(&samples[offset..]) {
                row[0] = w.mul_add(sample[0], row[0]);
                row[1] = w.mul_add(sample[1], row[1]);
            }
            output[2 * n..2 * n + 2].copy_from_slice(&row);
        }
    }
    output
}

// Build only one input tile at a time. Flattening [out, channel, kernel]
// in the converter lets all weighted convolutions share the projection path.
fn conv(
    run: &mut Run,
    key: &str,
    x: &[f32],
    k: usize,
    dilation: usize,
    stride: usize,
) -> Result<Vec<f32>, String> {
    let w = &run.g.matrices[key];
    let d = w.n_in() / k;
    let n = x.len() / d;
    let pad = if stride == 1 {
        dilation * (k - 1) / 2
    } else {
        stride.div_ceil(2)
    };
    let length = (n + 2 * pad - (k - 1) * dilation - 1) / stride + 1;
    let mut y = Vec::with_capacity(length * w.n_out());
    for start in (0..length).step_by(1024) {
        let count = (length - start).min(1024);
        let mut cols = vec![0.; count * d * k];
        cols.par_chunks_mut(d * k).enumerate().for_each(|(i, row)| {
            for t in 0..k {
                let at = ((start + i) * stride + t * dilation).wrapping_sub(pad);
                if at < n {
                    for (c, &v) in x[at * d..(at + 1) * d].iter().enumerate() {
                        row[c * k + t] = v;
                    }
                }
            }
        });
        y.extend(run.project(key, &cols)?);
    }
    Ok(y)
}

fn upsample(run: &mut Run, key: &str, x: &[f32], stride: usize) -> Result<Vec<f32>, String> {
    let bias = &run.g.vectors[&format!("{key}.bias")];
    let d = bias.len();
    let w = &run.g.matrices[key];
    let k = w.n_out() / d;
    let n = x.len() / w.n_in();
    let mut y = bias.repeat(n * stride);
    for (tile, part) in x.chunks(w.n_in() * 2048).enumerate() {
        let cols = run.project(key, part)?;
        for (i, row) in cols.chunks_exact(k * d).enumerate() {
            for (tap, src) in row.chunks_exact(d).enumerate() {
                let time = ((tile * 2048 + i) * stride + tap).wrapping_sub((k - stride) / 2);
                if time < n * stride {
                    add(&mut y[time * d..(time + 1) * d], src);
                }
            }
        }
    }
    Ok(y)
}

// Anti-aliased SnakeBeta: the released two polyphase filters include
// replicated edges. Index 5 is the left trim of the length-12 filter.
fn activation(g: &Graph, key: &str, x: &[f32]) -> Vec<f32> {
    let get = |suffix: &str| &g.vectors[&format!("{key}.{suffix}")];
    let alpha: Vec<_> = get("act.alpha").iter().map(|a| a.exp()).collect();
    let inv: Vec<_> = get("act.beta")
        .iter()
        .map(|b| 1. / (b.exp() + 1e-9))
        .collect();
    let up = get("upsample.filter");
    let down = get("downsample.lowpass.filter");
    let d = alpha.len();
    let n = x.len() / d;
    let mut high = vec![0.; 2 * x.len()];
    high.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
        for j in ((i + 5) % 2..12).step_by(2) {
            let t = ((i + 5).saturating_sub(j) / 2).min(n - 1);
            for (v, &s) in row.iter_mut().zip(&x[t * d..(t + 1) * d]) {
                *v += up[j] * s;
            }
        }
        for ((v, a), b) in row.iter_mut().zip(&alpha).zip(&inv) {
            *v *= 2.;
            *v += b * (*v * a).sin().powi(2);
        }
    });
    let mut low = vec![0.; x.len()];
    low.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
        for (j, h) in down.iter().enumerate() {
            let t = (2 * i + j).saturating_sub(5).min(2 * n - 1);
            for (v, &s) in row.iter_mut().zip(&high[t * d..(t + 1) * d]) {
                *v += h * s;
            }
        }
    });
    low
}

fn decode_channel(run: &mut Run, z: &[f32]) -> Result<Vec<f32>, String> {
    let mut x = z.to_vec();
    let g = run.g;
    latent_affine(
        &mut x,
        &g.vectors["audio.latents_mean"],
        &g.vectors["audio.latents_std"],
        true,
    );
    x = run.project("audio.dec_in_proj", &x)?;
    x = conv(run, "audio.decoder.conv_pre", &x, 7, 1, 1)?;
    for (i, stride) in [5, 5, 2, 2, 2, 2, 2].into_iter().enumerate() {
        x = upsample(run, &format!("audio.decoder.ups.{i}.0"), &x, stride)?;
        let mut sum = vec![0.; x.len()];
        for (j, k) in [3, 7, 11].into_iter().enumerate() {
            let p = format!("audio.decoder.resblocks.{}", 3 * i + j);
            let mut branch = x.clone();
            for (r, dilation) in [1, 3, 5].into_iter().enumerate() {
                let mut h = activation(g, &format!("{p}.activations.{}", 2 * r), &branch);
                h = conv(run, &format!("{p}.convs1.{r}"), &h, k, dilation, 1)?;
                h = activation(g, &format!("{p}.activations.{}", 2 * r + 1), &h);
                h = conv(run, &format!("{p}.convs2.{r}"), &h, k, 1, 1)?;
                add(&mut branch, &h);
            }
            add(&mut sum, &branch);
        }
        x = sum;
        for v in &mut x {
            *v /= 3.;
        }
        trace("h3.audio.upsample", Some(i), &x)?;
    }
    x = activation(g, "audio.decoder.activation_post", &x);
    x = conv(run, "audio.decoder.conv_post", &x, 7, 1, 1)?;
    if x.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite H3 audio output".into());
    }
    for v in &mut x {
        *v = v.clamp(-1., 1.);
    }
    Ok(x)
}

/// Channel-major latent rows -> interleaved stereo at 32 kHz.
pub(super) fn decode(g: &Graph, latents: &[f32]) -> Result<Vec<f32>, String> {
    if latents.is_empty() || !latents.len().is_multiple_of(64) {
        return Err("expected two H3 audio latent channels".into());
    }
    let mut run = g.run_filtered("audio.", 1024, |k| k.starts_with("audio.dec"))?;
    let (l, r) = latents.split_at(latents.len() / 2);
    let l = decode_channel(&mut run, l)?;
    let r = decode_channel(&mut run, r)?;
    let pcm: Vec<_> = l.into_iter().zip(r).flat_map(|(a, b)| [a, b]).collect();
    trace("h3.audio.pcm", None, &pcm)?;
    Ok(pcm)
}

fn snake(x: &mut [f32], alpha: &[f32]) {
    x.par_chunks_mut(alpha.len()).for_each(|row| {
        for (v, a) in row.iter_mut().zip(alpha) {
            *v += (*v * a).sin().powi(2) / (a + 1e-9);
        }
    });
}

fn encode_channel(run: &mut Run, pcm: &[f32]) -> Result<Vec<f32>, String> {
    let mut x = pcm.to_vec();
    x.resize(x.len().next_multiple_of(HOP), 0.);
    x = conv(run, "audio.encoder.block.0", &x, 7, 1, 1)?;
    for (i, stride) in [2, 4, 4, 5, 5].into_iter().enumerate() {
        let p = format!("audio.encoder.block.{}.block", i + 1);
        for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
            let b = format!("{p}.{j}.block");
            let mut h = x.clone();
            snake(&mut h, &run.g.vectors[&format!("{b}.0.alpha")]);
            h = conv(run, &format!("{b}.1"), &h, 7, dilation, 1)?;
            snake(&mut h, &run.g.vectors[&format!("{b}.2.alpha")]);
            add(&mut x, &run.project(&format!("{b}.3"), &h)?);
        }
        snake(&mut x, &run.g.vectors[&format!("{p}.3.alpha")]);
        x = conv(run, &format!("{p}.4"), &x, 2 * stride, 1, stride)?;
    }
    snake(&mut x, &run.g.vectors["audio.encoder.block.6.alpha"]);
    x = conv(run, "audio.encoder.block.7", &x, 3, 1, 1)?;
    let n = x.len() / 2048;
    let mut qkv = run.project(
        "audio.pre_block.attn.qkv",
        &run.norm("audio.pre_block.norm1", &x, 1e-5)?,
    )?;
    for row in qkv.as_chunks_mut::<6144>().0 {
        for (part, key) in
            row.as_chunks_mut::<2048>()
                .0
                .iter_mut()
                .zip(["q_bias", "zero_k_bias", "v_bias"])
        {
            add(part, &run.g.vectors[&format!("audio.pre_block.attn.{key}")]);
        }
    }
    let [q, k, v] = split_qkv(&qkv, 2048);
    let heads = attention_online(
        &q,
        &k,
        &v,
        AttentionSpec {
            query_tokens: n,
            key_tokens: n,
            query_heads: 8,
            key_value_heads: 8,
            head_dim: 256,
            causal: true,
            scale: 1. / 16.,
        },
    )?;
    let mut pooled = vec![0.; n * 32];
    for (values, out) in heads
        .as_chunks::<2048>()
        .0
        .iter()
        .zip(pooled.as_chunks_mut::<32>().0)
    {
        for head in values.as_chunks::<256>().0 {
            for (v, block) in out.iter_mut().zip(head.as_chunks::<8>().0) {
                *v += block.iter().sum::<f32>() / 64.;
            }
        }
    }
    let mut out = run.project(
        "audio.pre_block.proj",
        &run.norm("audio.pre_block.norm3", &x, 1e-5)?,
    )?;
    add(
        &mut out,
        &run.project("audio.pre_block.attn.proj", &pooled)?,
    );
    let x = run.norm("audio.pre_block.norm2", &out, 1e-5)?;
    let x = run.norm("audio.pre_block.mlp.norm", &x, 1e-5)?;
    let mut gate = run.project("audio.pre_block.mlp.w0", &x)?;
    gelu_inplace(&mut gate);
    for (a, b) in gate
        .iter_mut()
        .zip(run.project("audio.pre_block.mlp.w1", &x)?)
    {
        *a *= b;
    }
    add(&mut out, &run.project("audio.pre_block.mlp.w2", &gate)?);
    let mut mean = run.project("audio.mean_proj", &out)?;
    latent_affine(
        &mut mean,
        &run.g.vectors["audio.latents_mean"],
        &run.g.vectors["audio.latents_std"],
        false,
    );
    Ok(mean)
}

pub(super) fn encode(g: &Graph, pcm: &[f32]) -> Result<Vec<f32>, String> {
    if pcm.is_empty() || !pcm.len().is_multiple_of(2) || pcm.iter().any(|v| !v.is_finite()) {
        return Err("expected finite stereo input".into());
    }
    let mut run = g.run_filtered("audio.", 1024, |k| !k.starts_with("audio.dec"))?;
    let mut rows = Vec::new();
    for c in 0..2 {
        let mono: Vec<_> = pcm[c..].iter().step_by(2).copied().collect();
        rows.extend(encode_channel(&mut run, &mono)?);
    }
    trace("h3.audio.encoded", None, &rows)?;
    Ok(rows)
}
