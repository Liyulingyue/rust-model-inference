//! Running-floor Whisper features, Qwen3-Omni encoder and EdgeInstant aligner.
use crate::core::{
    tensor::{load_f32_tensor, GGMLType, TensorSource},
    thread_pool::ComputePool,
};
use crate::ops::{
    audio::{
        frontend::{streaming_log_mel_trimmed, RollingMel, HOP},
        transformer::{apply_gelu_erf, full_attention_into, layer_norm_rows, LayerNormWeights},
    },
    nn::{conv2d, Linear},
    vec_add_into,
};

pub(super) fn tokens(samples: &[f32]) -> Result<usize, String> {
    if samples.is_empty() || samples.len() > 16000 * 600 || samples.iter().any(|v| !v.is_finite()) {
        return Err("Expected finite 16 kHz audio up to 600 seconds".into());
    }
    let frames = samples.len().div_ceil(HOP);
    Ok(13 * (frames / 100) + (frames % 100).div_ceil(8))
}

pub(super) fn validate(s: &dyn TensorSource) -> Result<(), String> {
    let check = |name: &str, dims: &[u64]| super::tensor(s, name, dims, &[GGMLType::F32]);
    let pair = |name: &str, dims: &[u64]| {
        check(&format!("{name}.weight"), dims)?;
        check(&format!("{name}.bias"), &dims[dims.len() - 1..])
    };
    check("audio_special.weight", &[2048, 3])?;
    check("align.out_scale", &[1])?;
    pair("align.norm", &[2048])?;
    pair("align.proj", &[2048, 16384])?;
    pair("align.proj2", &[16384, 2048])?;
    for i in 1..=3 {
        pair(
            &format!("audio_tower.conv2d{i}"),
            &[3, 3, if i == 1 { 1 } else { 480 }, 480],
        )?;
    }
    check("audio_tower.conv_out.weight", &[7680, 1024])?;
    for i in 0..24 {
        let p = format!("audio_tower.layers.{i}");
        for n in ["self_attn_layer_norm", "final_layer_norm"] {
            pair(&format!("{p}.{n}"), &[1024])?;
        }
        for n in ["q", "k", "v", "out"] {
            pair(&format!("{p}.self_attn.{n}_proj"), &[1024, 1024])?;
        }
        pair(&format!("{p}.fc1"), &[1024, 4096])?;
        pair(&format!("{p}.fc2"), &[4096, 1024])?;
    }
    pair("audio_tower.ln_post", &[1024])?;
    pair("audio_tower.proj1", &[1024, 1024])?;
    pair("audio_tower.proj2", &[1024, 2048])
}

// The right context lets the final STFT window see zeroes instead of
// reflecting the recording. Keep its peak in the last block before trimming.
fn features(
    samples: &[f32],
    chunk: usize,
    cache: Option<(&mut RollingMel, usize)>,
) -> Result<(Vec<f32>, usize), String> {
    let frames = samples.len().div_ceil(HOP);
    let mut input = samples.to_vec();
    input.resize((frames + 3).min(3000).max(frames) * HOP, 0.);
    let fresh;
    let mel = if let Some((cache, advance)) = cache {
        cache
            .trimmed(&input, advance)
            .map_err(|e| format!("audio frontend: {e:?}"))?
    } else {
        fresh = streaming_log_mel_trimmed(&input).map_err(|e| format!("audio frontend: {e:?}"))?;
        &fresh
    };
    let mut values = vec![0.; 128 * frames];
    let mut peak = f32::NEG_INFINITY;
    for start in (0..frames).step_by(100) {
        let end = (start + 100).min(mel.frames);
        for row in mel.raw.chunks_exact(mel.frames) {
            peak = row[start..end].iter().copied().fold(peak, f32::max);
        }
        for (dest, row) in values
            .chunks_exact_mut(frames)
            .zip(mel.raw.chunks_exact(mel.frames))
        {
            for t in start..end.min(frames) {
                dest[t] = (row[t].max(peak - 8.) + 4.) * 0.25;
            }
        }
    }
    if chunk == 48 {
        for x in &mut values {
            *x = half::f16::from_f32(*x).to_f32();
        }
    }
    Ok((values, frames))
}

fn tower_input(
    s: &dyn TensorSource,
    (mel, frames): (Vec<f32>, usize),
    pool: &ComputePool,
    chunk: usize,
    relaxed: bool,
) -> Result<Vec<f32>, String> {
    let mut conv = Vec::new();
    for i in 1..=3 {
        let prefix = format!("audio_tower.conv2d{i}");
        let w = load_f32_tensor(
            s,
            &format!("{prefix}.weight"),
            &[3, 3, if i == 1 { 1 } else { 480 }, 480],
        )?;
        let b = load_f32_tensor(s, &format!("{prefix}.bias"), &[480])?;
        conv.push((w, b));
    }
    let width = frames.min(chunk);
    let out_width = width.div_ceil(8);
    let mut packed = Vec::new();
    for start in (0..frames).step_by(chunk) {
        let n = (frames - start).min(width);
        let mut x = vec![0.; 128 * width];
        for (dest, row) in x.chunks_exact_mut(width).zip(mel.chunks_exact(frames)) {
            dest[..n].copy_from_slice(&row[start..start + n]);
        }
        let mut shape = [1, 128, width];
        for (w, b) in &conv {
            (x, shape) = if relaxed {
                crate::ops::nn::downsample_3x3(pool, &x, shape, w, b)?
            } else {
                conv2d(
                    pool,
                    &x,
                    shape,
                    w,
                    [480, shape[0], 3, 3],
                    Some(b),
                    [2, 2],
                    [1, 1],
                    [1, 1],
                    1,
                )?
            };
            apply_gelu_erf(&mut x)?;
        }
        for t in 0..n.div_ceil(8) {
            packed.extend(x.chunks_exact(out_width).map(|row| row[t]));
        }
    }
    let rows = packed.len() / 7680;
    let proj = Linear::from_source(s, "audio_tower.conv_out.weight", None, 7680, 1024)?;
    let mut hidden = if relaxed {
        proj.forward_relaxed(pool, &packed, rows)?
    } else {
        proj.forward(pool, &packed, rows)?
    };
    // Positional embeddings restart at each CNN boundary.
    for (t, row) in hidden.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
        for i in 0..512 {
            let phase = (t % out_width) as f32 * (-10000f32.ln() * i as f32 / 511.).exp();
            let (sin, cos) = phase.sin_cos();
            row[i] += sin;
            row[512 + i] += cos;
        }
    }
    Ok(hidden)
}

pub(super) fn encode(
    s: &dyn TensorSource,
    samples: &[f32],
    pool: &ComputePool,
) -> Result<Vec<f32>, String> {
    encode_chunks(s, samples, pool, 100, false)
}

impl super::Voice {
    pub(super) fn encode_wave(
        &self,
        s: &dyn TensorSource,
        samples: &[f32],
        chunk: usize,
    ) -> Result<Vec<f32>, String> {
        self.encode_rolling(s, samples, chunk, None)
    }

    pub(super) fn encode_rolling(
        &self,
        s: &dyn TensorSource,
        samples: &[f32],
        chunk: usize,
        cache: Option<(&mut RollingMel, usize)>,
    ) -> Result<Vec<f32>, String> {
        tokens(samples)?;
        let prepared = features(samples, chunk, cache)?;
        #[cfg(feature = "vulkan")]
        if self.opts.compute != crate::compute::ComputePolicy::Cpu {
            // Acquire in the same order as the state head. CPU work can
            // proceed while speech is using the device.
            let _permit = (chunk == 48).then(|| self.schedule.enter());
            let lease = self.encoder.acquire(self.opts.compute, false)?;
            if let Some(device) = lease.graph.as_ref() {
                let out = device
                    .borrow_mut()
                    .audio(s, &prepared.0, prepared.1, chunk)?;
                checkpoint(&out);
                return Ok(out);
            }
        }
        encode_prepared(s, prepared, &self.opts.pool, chunk, true)
    }
}

#[cfg(test)]
pub(super) fn state_vectors(
    s: &dyn TensorSource,
    samples: &[f32],
    pool: &ComputePool,
) -> Result<Vec<f32>, String> {
    if samples.len() != 24 * 2560 {
        return Err("Expected a 24-frame microphone window".into());
    }
    encode_chunks(s, samples, pool, 48, true)
}

pub(super) fn encode_chunks(
    s: &dyn TensorSource,
    samples: &[f32],
    pool: &ComputePool,
    chunk: usize,
    relaxed: bool,
) -> Result<Vec<f32>, String> {
    encode_prepared(s, features(samples, chunk, None)?, pool, chunk, relaxed)
}

fn encode_prepared(
    s: &dyn TensorSource,
    mel: (Vec<f32>, usize),
    pool: &ComputePool,
    chunk: usize,
    relaxed: bool,
) -> Result<Vec<f32>, String> {
    let hidden = tower_input(s, mel, pool, chunk, relaxed)?;
    let scale = load_f32_tensor(s, "align.out_scale", &[1])?[0];
    let mut embeddings = Vec::new();
    // Eight CNN chunks form one independent bidirectional attention window.
    for window in hidden.chunks(8 * chunk.div_ceil(8) * 1024) {
        let rows = window.len() / 1024;
        let norm = |name: &str, x: &[f32]| {
            let weights = LayerNormWeights::load(s, name, &[(x.len() / rows) as u64])?;
            let mut y = Vec::new();
            layer_norm_rows(x, rows, &weights, 1e-5, &mut y)?;
            Ok::<_, String>(y)
        };
        let linear = |name: &str, x: &[f32], out| {
            let proj = Linear::from_source(
                s,
                &format!("{name}.weight"),
                Some(&format!("{name}.bias")),
                x.len() / rows,
                out,
            )?;
            if relaxed {
                proj.forward_relaxed(pool, x, rows)
            } else {
                proj.forward(pool, x, rows)
            }
        };
        let mut x = window.to_vec();
        for i in 0..24 {
            let p = format!("audio_tower.layers.{i}");
            let h = norm(&format!("{p}.self_attn_layer_norm"), &x)?;
            let qkv = |key| linear(&format!("{p}.self_attn.{key}_proj"), &h, 1024);
            let mut a = Vec::new();
            full_attention_into(
                &qkv("q")?,
                &qkv("k")?,
                &qkv("v")?,
                rows,
                16,
                64,
                &mut Vec::new(),
                &mut a,
            )?;
            vec_add_into(
                &linear(&format!("{p}.self_attn.out_proj"), &a, 1024)?,
                &mut x,
            );
            let h = norm(&format!("{p}.final_layer_norm"), &x)?;
            let mut h = linear(&format!("{p}.fc1"), &h, 4096)?;
            apply_gelu_erf(&mut h)?;
            vec_add_into(&linear(&format!("{p}.fc2"), &h, 1024)?, &mut x);
        }
        let mut x = linear("audio_tower.proj1", &norm("audio_tower.ln_post", &x)?, 1024)?;
        apply_gelu_erf(&mut x)?;
        let x = linear("audio_tower.proj2", &x, 2048)?;
        let mut x = linear("align.proj", &norm("align.norm", &x)?, 16384)?;
        apply_gelu_erf(&mut x)?;
        embeddings.extend(
            linear("align.proj2", &x, 2048)?
                .into_iter()
                .map(|v| v * scale),
        );
    }
    checkpoint(&embeddings);
    Ok(embeddings)
}
fn checkpoint(embeddings: &[f32]) {
    #[cfg(not(feature = "parity-trace"))]
    let _ = embeddings;
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        "edgeinstant.audio",
        None,
        &[embeddings.len() / 2048, 2048],
        embeddings,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn token_count_restarts_stride_after_each_chunk() {
        for (n, count) in [
            (1, 1),
            (1280, 1),
            (1281, 2),
            (16000, 13),
            (16001, 14),
            (32000, 26),
        ] {
            assert_eq!(tokens(&vec![0.; n]).unwrap(), count);
        }
        assert!(tokens(&[]).is_err());
        assert!(tokens(&[f32::NAN]).is_err());
    }
}
