//! Wan2.1 causal video decoder. Each iteration consumes one latent frame.
use crate::core::tensor::{load_f32_tensor_flat, require_tensor_meta, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::nn::{attention_online, conv3d_with_options, AttentionSpec, Conv3dSpec};

const MEAN: [f32; 16] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD: [f32; 16] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.9160,
];

struct Video {
    data: Vec<f32>,
    shape: [usize; 4],
}

#[derive(Default)]
struct History {
    // Two preceding input frames per channel, including left zero padding.
    frames: Vec<f32>,
}

fn tensor(s: &dyn TensorSource, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
    let name = format!("vae.{name}");
    let dims: Vec<_> = shape.iter().rev().map(|&v| v as u64).collect();
    require_tensor_meta(s, &name, &dims, &[GGMLType::F32])?;
    load_f32_tensor_flat(s, &name, shape.iter().product())
}

struct Conv {
    weights: Vec<f32>,
    bias: Vec<f32>,
    shape: [usize; 5],
}

impl Conv {
    fn load(s: &dyn TensorSource, name: &str, dims: &[usize]) -> Result<Self, String> {
        let shape = match *dims {
            [o, i, h, w] => [o, i, 1, h, w],
            [o, i, t, h, w] => [o, i, t, h, w],
            _ => return Err(format!("invalid decoder convolution shape {dims:?}")),
        };
        Ok(Self {
            weights: tensor(s, &format!("{name}.weight"), dims)?,
            bias: tensor(s, &format!("{name}.bias"), &dims[..1])?,
            shape,
        })
    }

    fn run(
        &self,
        x: &Video,
        history: Option<&mut History>,
        pool: &ComputePool,
    ) -> Result<Video, String> {
        let [c, t, h, w] = x.shape;
        let [_, _, kt, kh, kw] = self.shape;
        let plane = h * w;
        let padded;
        let (data, depth) = if let Some(history) = history {
            let prior = kt - 1;
            let depth = t + prior;
            history.frames.resize(c * prior * plane, 0.);
            let mut joined = Vec::with_capacity(c * depth * plane);
            for (saved, cur) in history
                .frames
                .chunks_exact_mut(prior * plane)
                .zip(x.data.chunks_exact(t * plane))
            {
                joined.extend_from_slice(saved);
                joined.extend_from_slice(cur);
                saved.copy_from_slice(&joined[joined.len() - prior * plane..]);
            }
            padded = joined;
            (&padded[..], depth)
        } else {
            (&x.data[..], t)
        };
        let (data, shape) = conv3d_with_options(
            pool,
            data,
            [c, depth, h, w],
            &self.weights,
            self.shape,
            Some(&self.bias),
            Conv3dSpec {
                padding: [0, kh / 2, kw / 2],
                ..Default::default()
            },
        )?;
        Ok(Video { data, shape })
    }
}

fn normalize(x: &mut Video, gamma: &[f32], silu: bool) {
    let [c, t, h, w] = x.shape;
    let n = t * h * w;
    let mut scales = vec![0f32; n];
    for channel in x.data.chunks_exact(n) {
        for (sum, &value) in scales.iter_mut().zip(channel) {
            *sum += value * value;
        }
    }
    for scale in &mut scales {
        *scale = (c as f32).sqrt() / scale.sqrt().max(1e-12);
    }
    for (channel, &g) in x.data.chunks_exact_mut(n).zip(gamma) {
        for (value, &scale) in channel.iter_mut().zip(&scales) {
            *value *= scale * g;
            if silu {
                *value /= 1. + (-*value).exp();
            }
        }
    }
}

struct Residual {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    conv1: Conv,
    conv2: Conv,
    shortcut: Option<Conv>,
}
impl Residual {
    fn load(s: &dyn TensorSource, name: &str, i: usize, o: usize) -> Result<Self, String> {
        let r = format!("{name}.residual");
        Ok(Self {
            norm1: tensor(s, &format!("{r}.0.gamma"), &[i, 1, 1, 1])?,
            norm2: tensor(s, &format!("{r}.3.gamma"), &[o, 1, 1, 1])?,
            conv1: Conv::load(s, &format!("{r}.2"), &[o, i, 3, 3, 3])?,
            conv2: Conv::load(s, &format!("{r}.6"), &[o, o, 3, 3, 3])?,
            shortcut: if i != o {
                Some(Conv::load(
                    s,
                    &format!("{name}.shortcut"),
                    &[o, i, 1, 1, 1],
                )?)
            } else {
                None
            },
        })
    }
    fn run(
        &self,
        mut x: Video,
        cache: &mut [History; 2],
        pool: &ComputePool,
    ) -> Result<Video, String> {
        let skip = match &self.shortcut {
            Some(conv) => conv.run(&x, None, pool)?.data,
            None => x.data.clone(),
        };
        normalize(&mut x, &self.norm1, true);
        let mut x = self.conv1.run(&x, Some(&mut cache[0]), pool)?;
        normalize(&mut x, &self.norm2, true);
        let mut x = self.conv2.run(&x, Some(&mut cache[1]), pool)?;
        for (v, s) in x.data.iter_mut().zip(skip) {
            *v += s;
        }
        Ok(x)
    }
}

struct Attention {
    norm: Vec<f32>,
    qkv: Conv,
    proj: Conv,
}
impl Attention {
    fn run(&self, mut x: Video, pool: &ComputePool) -> Result<Video, String> {
        // The middle block runs before temporal expansion.
        let [c, t, h, w] = x.shape;
        debug_assert_eq!(t, 1);
        let residual = x.data.clone();
        normalize(&mut x, &self.norm, false);
        let projected = self.qkv.run(&x, None, pool)?;
        let n = h * w;
        let rows: Vec<Vec<f32>> = projected
            .data
            .chunks_exact(c * n)
            .map(|channels| {
                (0..n * c)
                    .map(|idx| channels[(idx % c) * n + idx / c])
                    .collect()
            })
            .collect();
        let attended = attention_online(
            &rows[0],
            &rows[1],
            &rows[2],
            AttentionSpec {
                query_tokens: n,
                key_tokens: n,
                query_heads: 1,
                key_value_heads: 1,
                head_dim: c,
                causal: false,
                scale: 1. / (c as f32).sqrt(),
            },
        )?;
        for (idx, v) in x.data.iter_mut().enumerate() {
            *v = attended[(idx % n) * c + idx / n];
        }
        let mut x = self.proj.run(&x, None, pool)?;
        for (v, s) in x.data.iter_mut().zip(residual) {
            *v += s;
        }
        Ok(x)
    }
}

fn temporal_upsample(
    x: Video,
    conv: &Conv,
    first: bool,
    history: &mut History,
    pool: &ComputePool,
) -> Result<Video, String> {
    // The first latent bypasses the time convolution entirely, including its cache.
    if first {
        return Ok(x);
    }
    let [c, t, h, w] = x.shape;
    let plane = h * w;
    let doubled = conv.run(&x, Some(history), pool)?;
    let mut data = Vec::with_capacity(doubled.data.len());
    for channel in 0..c {
        for frame in 0..t {
            for part in 0..2 {
                let start = ((part * c + channel) * t + frame) * plane;
                data.extend_from_slice(&doubled.data[start..start + plane]);
            }
        }
    }
    Ok(Video {
        data,
        shape: [c, 2 * t, h, w],
    })
}

fn spatial_upsample(x: Video, conv: &Conv, pool: &ComputePool) -> Result<Video, String> {
    let [c, t, h, w] = x.shape;
    let mut data = Vec::with_capacity(x.data.len() * 4);
    for row in x.data.chunks_exact(w) {
        let start = data.len();
        for &v in row {
            data.extend_from_slice(&[v, v]);
        }
        data.extend_from_within(start..);
    }
    conv.run(
        &Video {
            data,
            shape: [c, t, 2 * h, 2 * w],
        },
        None,
        pool,
    )
}

struct Stage {
    blocks: Vec<Residual>,
    time: Option<Conv>,
    space: Option<Conv>,
}
pub(super) struct Decoder {
    post: Conv,
    input: Conv,
    middle: [Residual; 2],
    attn: Attention,
    stages: Vec<Stage>,
    norm: Vec<f32>,
    head: Conv,
}
impl Decoder {
    pub(super) fn load(s: &dyn TensorSource) -> Result<Self, String> {
        let mut stages = Vec::new();
        let mut index = 0;
        let mut input = 384;
        for (stage, channels) in [384, 384, 192, 96].into_iter().enumerate() {
            let mut blocks = Vec::new();
            for _ in 0..3 {
                blocks.push(Residual::load(
                    s,
                    &format!("decoder.upsamples.{index}"),
                    input,
                    channels,
                )?);
                input = channels;
                index += 1;
            }
            let name = format!("decoder.upsamples.{index}");
            let time = if stage < 2 {
                Some(Conv::load(
                    s,
                    &format!("{name}.time_conv"),
                    &[channels * 2, channels, 3, 1, 1],
                )?)
            } else {
                None
            };
            let space = if stage < 3 {
                input = channels / 2;
                index += 1;
                Some(Conv::load(
                    s,
                    &format!("{name}.resample.1"),
                    &[input, channels, 3, 3],
                )?)
            } else {
                None
            };
            stages.push(Stage {
                blocks,
                time,
                space,
            });
        }
        Ok(Self {
            post: Conv::load(s, "conv2", &[16, 16, 1, 1, 1])?,
            input: Conv::load(s, "decoder.conv1", &[384, 16, 3, 3, 3])?,
            middle: [
                Residual::load(s, "decoder.middle.0", 384, 384)?,
                Residual::load(s, "decoder.middle.2", 384, 384)?,
            ],
            attn: Attention {
                norm: tensor(s, "decoder.middle.1.norm.gamma", &[384, 1, 1])?,
                qkv: Conv::load(s, "decoder.middle.1.to_qkv", &[1152, 384, 1, 1])?,
                proj: Conv::load(s, "decoder.middle.1.proj", &[384, 384, 1, 1])?,
            },
            stages,
            norm: tensor(s, "decoder.head.0.gamma", &[96, 1, 1, 1])?,
            head: Conv::load(s, "decoder.head.2", &[3, 96, 3, 3, 3])?,
        })
    }

    pub(super) fn decode(
        &self,
        latent: &[f32],
        shape: [usize; 4],
        pool: &ComputePool,
    ) -> Result<Vec<f32>, String> {
        let [c, t, h, w] = shape;
        if c != 16
            || shape.contains(&0)
            || shape.iter().try_fold(1usize, |v, &s| v.checked_mul(s)) != Some(latent.len())
        {
            return Err(format!(
                "invalid Wan VAE latent dimensions {shape:?} for {} values",
                latent.len()
            ));
        }
        let frames = (t - 1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(1))
            .ok_or("Wan VAE frame count overflow")?;
        let out_size = [3, frames, h, w, 64]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or("Wan VAE output size overflow")?;
        let mut output = vec![0.; out_size];
        let (mut input_cache, mut head_cache) = (History::default(), History::default());
        let mut mid_cache: [[History; 2]; 2] = Default::default();
        let mut block_cache: [[[History; 2]; 3]; 4] = Default::default();
        let mut time_cache: [History; 2] = Default::default();
        let plane = h * w;
        for f in 0..t {
            let mut data = Vec::with_capacity(c * plane);
            for ch in 0..c {
                let offset = (ch * t + f) * plane;
                let inverse_std = 1. / STD[ch];
                data.extend(
                    latent[offset..offset + plane]
                        .iter()
                        .map(|v| v / inverse_std + MEAN[ch]),
                );
            }
            let x = self.post.run(
                &Video {
                    data,
                    shape: [c, 1, h, w],
                },
                None,
                pool,
            )?;
            let x = self.input.run(&x, Some(&mut input_cache), pool)?;
            let x = self.middle[0].run(x, &mut mid_cache[0], pool)?;
            let x = self.attn.run(x, pool)?;
            let mut x = self.middle[1].run(x, &mut mid_cache[1], pool)?;
            for (stage_idx, stage) in self.stages.iter().enumerate() {
                for (block, history) in stage.blocks.iter().zip(&mut block_cache[stage_idx]) {
                    x = block.run(x, history, pool)?;
                }
                if let Some(conv) = &stage.time {
                    x = temporal_upsample(x, conv, f == 0, &mut time_cache[stage_idx], pool)?;
                }
                if let Some(conv) = &stage.space {
                    x = spatial_upsample(x, conv, pool)?;
                }
            }
            normalize(&mut x, &self.norm, true);
            let rgb = self.head.run(&x, Some(&mut head_cache), pool)?;
            let pos = if f == 0 { 0 } else { 1 + 4 * (f - 1) };
            let pixels = plane * 64;
            for (ch, src) in rgb.data.chunks_exact(rgb.shape[1] * pixels).enumerate() {
                let offset = (ch * frames + pos) * pixels;
                for (dst, &value) in output[offset..].iter_mut().zip(src) {
                    *dst = value.clamp(-1., 1.);
                }
            }
        }
        Ok(output)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    // The fixture contains three nonconstant latent frames, exercising the first
    // temporal hop, the second hop, both cache rollovers, and spatial attention.
    #[test]
    #[ignore = "set WAN21_GGUF to a converted official checkpoint"]
    fn decoder_matches_official_cpu() {
        use crate::core::loader::GGUFLoader;
        let loader = GGUFLoader::from_file(std::env::var("WAN21_GGUF").unwrap()).unwrap();
        let decoder = Decoder::load(&loader).unwrap();
        let latent: Vec<_> = (0..192).map(|i| ((i % 31) as f32 - 15.) / 8.).collect();
        let got = decoder
            .decode(&latent, [16, 3, 2, 2], &ComputePool::new(4))
            .unwrap();
        let expected: Vec<_> = include_bytes!("fixtures/vae_cpu.f32")
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(got.len(), expected.len());
        let mut max_abs = 0f32;
        let mut sq_error = 0f64;
        let mut sq_reference = 0f64;
        for (&value, &reference) in got.iter().zip(&expected) {
            assert!(value.is_finite());
            let delta = value - reference;
            max_abs = max_abs.max(delta.abs());
            sq_error += f64::from(delta).powi(2);
            sq_reference += f64::from(reference).powi(2);
        }
        let relative_rmse = (sq_error / sq_reference).sqrt();
        eprintln!(
            "Wan VAE official CPU comparison: max_abs={max_abs}, relative_rmse={relative_rmse}"
        );
        assert!(max_abs < 0.003 && relative_rmse < 0.001);
    }

    #[test]
    fn cached_convolution_keeps_two_frames_per_channel() {
        let pool = ComputePool::new(1);
        let conv = Conv {
            weights: vec![1., 2., 3., 4., 5., 6.],
            bias: vec![0.],
            shape: [1, 2, 3, 1, 1],
        };
        let mut history = History::default();
        let mut got = Vec::new();
        for (a, b) in [(1., 10.), (2., 20.), (3., 30.)] {
            let x = Video {
                data: vec![a, b],
                shape: [2, 1, 1, 1],
            };
            got.extend(conv.run(&x, Some(&mut history), &pool).unwrap().data);
        }
        assert_eq!(got, [63., 178., 334.]);
    }

    #[test]
    fn temporal_upsampling_skips_first_frame_and_starts_with_empty_history() {
        let pool = ComputePool::new(1);
        let conv = Conv {
            weights: vec![1., 1., 1., 0., 0., 2.],
            bias: vec![0., 0.],
            shape: [2, 1, 3, 1, 1],
        };
        let mut history = History::default();
        let input = |frames: &[f32]| Video {
            data: frames.to_vec(),
            shape: [1, frames.len(), 1, 1],
        };
        let first = temporal_upsample(input(&[7.]), &conv, true, &mut history, &pool).unwrap();
        assert_eq!(first.data, [7.]);
        let next = temporal_upsample(input(&[3., 5.]), &conv, false, &mut history, &pool).unwrap();
        assert_eq!(next.data, [3., 6., 8., 10.]);
        let last = temporal_upsample(input(&[4.]), &conv, false, &mut history, &pool).unwrap();
        assert_eq!(last.data, [12., 8.]);
    }
}
