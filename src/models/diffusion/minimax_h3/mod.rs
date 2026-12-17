//! MiniMax-H3 joint video and stereo audio generation.
#[cfg(test)]
mod tests;

mod weights;
use crate::core::tensor::{MetaValue, TensorSource};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Fl2va,
    Ref2va,
}

impl Variant {
    fn name(self) -> &'static str {
        match self {
            Self::Fl2va => "fl2va",
            Self::Ref2va => "ref2va",
        }
    }
}

pub fn matches_model(source: &dyn TensorSource) -> bool {
    source
        .metadata("general.architecture")
        .and_then(MetaValue::to_string_val)
        == Some("minimax_h3")
}

mod audio;
pub(crate) use audio::resample_reference;

fn trace(name: &str, layer: Option<usize>, values: &[f32]) -> Result<(), String> {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::checkpoint(name, layer, &[values.len()], values)
            .map_err(|e| format!("write H3 parity trace {name}: {e}"))?;
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, values);
    Ok(())
}

fn add(x: &mut [f32], y: &[f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (v, r) in x.iter_mut().zip(y) {
        *v += r;
    }
}

fn latent_affine(x: &mut [f32], mean: &[f32], std: &[f32], decode: bool) {
    for row in x.chunks_exact_mut(mean.len()) {
        for ((v, &m), &s) in row.iter_mut().zip(mean).zip(std) {
            *v = if decode { *v * s + m } else { (*v - m) / s };
        }
    }
}

fn split_qkv(x: &[f32], dim: usize) -> [Vec<f32>; 3] {
    let mut y = std::array::from_fn(|_| Vec::with_capacity(x.len() / 3));
    for row in x.chunks_exact(3 * dim) {
        for (part, src) in y.iter_mut().zip(row.chunks_exact(dim)) {
            part.extend_from_slice(src);
        }
    }
    y
}

mod video;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Grid {
    t: usize,
    h: usize,
    w: usize,
}

impl Grid {
    fn len(self) -> usize {
        self.t * self.h * self.w
    }
    fn coords(self, i: usize) -> [usize; 3] {
        [i / self.w / self.h, i / self.w % self.h, i % self.w]
    }
    fn index(self, t: usize, y: usize, x: usize) -> usize {
        (t * self.h + y) * self.w + x
    }
}

/// Contiguous RGB8 frames, in temporal order at 24 fps. A still has one frame.
pub struct Frames {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl Frames {
    /// Apply the same two-pass resampling as the image conditioner. The
    /// app calls this on one decoded frame at a time.
    pub(crate) fn resize_video(&mut self, width: usize, height: usize) -> Result<(), String> {
        pipeline::resize(self, width, height, false)
    }

    fn grid(&self) -> Result<Grid, String> {
        let n = self
            .height
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(3))
            .filter(|&n| n > 0)
            .ok_or("invalid H3 frame size")?;
        if self.rgb.is_empty() || !self.rgb.len().is_multiple_of(n) {
            return Err("incomplete H3 RGB frames".into());
        }
        Ok(Grid {
            t: self.rgb.len() / n,
            h: self.height,
            w: self.width,
        })
    }
}

// All four transformers rotate halves of a head (or of a prefix of it).
struct Rotary {
    half: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Rotary {
    fn new(n: usize, half: usize, angle: impl Fn(usize, usize) -> f32) -> Self {
        let mut cos = Vec::with_capacity(n * half);
        let mut sin = Vec::with_capacity(n * half);
        for i in 0..n {
            for j in 0..half {
                let (s, c) = angle(i, j).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        Self { half, cos, sin }
    }

    fn apply(&self, x: &mut [f32], dim: usize) {
        let n = self.cos.len() / self.half;
        let width = x.len() / n;
        for ((row, c), s) in x
            .chunks_exact_mut(width)
            .zip(self.cos.chunks_exact(self.half))
            .zip(self.sin.chunks_exact(self.half))
        {
            for head in row.chunks_exact_mut(dim) {
                crate::ops::rope::neox::rope_neox_apply_coefficients(
                    &mut head[..2 * self.half],
                    2 * self.half,
                    c,
                    s,
                );
            }
        }
    }
}

fn attention(
    [q, k, v]: [Vec<f32>; 3],
    heads: usize,
    kv: usize,
    dim: usize,
    causal: bool,
) -> Result<Vec<f32>, String> {
    use crate::ops::nn::{attention_online, AttentionSpec};
    let n = q.len() / (heads * dim);
    attention_online(
        &q,
        &k,
        &v,
        AttentionSpec {
            query_tokens: n,
            key_tokens: n,
            query_heads: heads,
            key_value_heads: kv,
            head_dim: dim,
            causal,
            // Qwen computes head_dim**-0.5 as a scalar before casting it
            // to the attention dtype. Rounding sqrt(72) first shifts the
            // logit scale in every ViT layer.
            scale: (dim as f64).sqrt().recip() as f32,
        },
    )
}

fn rms(x: &[f32], weights: &[f32], eps: f32) -> Result<Vec<f32>, String> {
    crate::ops::nn::rms_norm_rows(x, x.len() / weights.len(), weights, eps)
}

fn swiglu(mut x: Vec<f32>, width: usize) -> Vec<f32> {
    for i in 0..x.len() / (2 * width) {
        let start = i * 2 * width;
        let (gate, up) = x[start..start + 2 * width].split_at_mut(width);
        crate::ops::silu_mul_inplace(gate, up);
        x.copy_within(start + width..start + 2 * width, i * width);
    }
    x.truncate(x.len() / 2);
    x
}

mod conditioning;
mod resample;
mod vision;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    First,
    Last,
    Image,
    Video,
    Audio,
}

/// FL2VA accepts first and/or last. Ref2VA accepts an ordered list of
/// images, videos (optionally with sound) and stereo soundtracks. Supply
/// videos at 24 fps, sized by Options::video_canvas, and PCM at 32 kHz.
pub struct Reference {
    pub kind: Kind,
    pub frames: Option<Frames>,
    pub pcm: Vec<f32>,
}

mod layout;

mod transformer;

mod pipeline;
pub use pipeline::{Engine, Options, Output};
