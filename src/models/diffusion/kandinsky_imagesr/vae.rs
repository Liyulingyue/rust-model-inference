use super::math::{bf16, floats, for_each_chunk_mut, round, Attention, Projection};
use super::{trace, LATENT, LATENT_CHANNELS, TILE};
use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::core::tensor::TensorSource;
use crate::ops::nn::group_norm_ncthw;
use crate::ops::{sum_f32, sum_sq_centered_f32};
use crate::ComputePool;

pub(super) const BLOCK_OUT_CHANNELS: [usize; 4] = [128, 256, 512, 512];
pub(super) const MID_CHANNELS: usize = BLOCK_OUT_CHANNELS[BLOCK_OUT_CHANNELS.len() - 1];
pub(super) const LAYERS_PER_BLOCK: usize = 2;
pub(super) const GROUPS: usize = 32;
pub(super) const IMAGE_CHANNELS: usize = 3;
const GROUP_NORM_EPS: f32 = 1e-6;

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Norm {
    fn load(source: &dyn TensorSource, name: &str, channels: usize) -> Result<Self, String> {
        let shape = [channels as u64];
        Ok(Self {
            weight: floats(source, &format!("{name}.weight"), &shape)?,
            bias: floats(source, &format!("{name}.bias"), &shape)?,
        })
    }

    fn forward(&self, run: &Run<'_, '_, '_>, x: &[f32], side: usize) -> Result<Vec<f32>, String> {
        let channels = self.weight.len();
        if !run.bf16_stats {
            // ImageSR 1.2 decodes under BF16 autocast. CUDA, ROCm and MPS keep
            // GroupNorm's output in F32; the next projection or convolution
            // consumes it under BF16 autocast.
            return group_norm_ncthw(
                x,
                [channels, 1, side, side],
                GROUPS,
                &self.weight,
                &self.bias,
                GROUP_NORM_EPS,
            );
        }
        if cfg!(target_os = "macos") {
            // Encoder BF16 GroupNorm on MPS keeps F32 moments and rounds its
            // output before SiLU, matching the reference without autocast.
            let mut output = group_norm_ncthw(
                x,
                [channels, 1, side, side],
                GROUPS,
                &self.weight,
                &self.bias,
                GROUP_NORM_EPS,
            )?;
            round(&mut output);
            return Ok(output);
        }
        let plane = side * side;
        if plane == 0 || x.len() != channels * plane || channels % GROUPS != 0 {
            return Err("Invalid Kandinsky ImageSR GroupNorm geometry".into());
        }
        let group_channels = channels / GROUPS;
        let group_len = group_channels * plane;
        let mut out = vec![0.0; x.len()];
        for_each_chunk_mut(run.pool, &mut out, group_len, |group, out| {
            let input = &x[group * group_len..(group + 1) * group_len];
            let mean = (sum_f32(input) / group_len as f64) as f32;
            let var = (sum_sq_centered_f32(input, mean) / group_len as f64) as f32;
            // Outside autocast, the encoder's GroupNorm stores its moments in BF16.
            let inverse = bf16((var + bf16(GROUP_NORM_EPS)).sqrt().recip());
            let mean = bf16(mean);
            for (i, (dst, src)) in out
                .chunks_exact_mut(plane)
                .zip(input.chunks_exact(plane))
                .enumerate()
            {
                let channel = group * group_channels + i;
                let scale = inverse * self.weight[channel];
                let shift = self.bias[channel] - scale * mean;
                for (out, &x) in dst.iter_mut().zip(src) {
                    *out = x * scale + shift;
                }
            }
            round(out);
        });
        Ok(out)
    }

    fn silu(&self, run: &Run<'_, '_, '_>, x: &[f32], side: usize) -> Result<Vec<f32>, String> {
        let mut out = self.forward(run, x, side)?;
        crate::ops::silu_inplace(&mut out);
        round(&mut out);
        Ok(out)
    }
}

struct Conv<'a> {
    linear: Projection<'a>,
    input: usize,
    output: usize,
    kernel: usize,
}

impl<'a> Conv<'a> {
    fn load(
        source: &'a dyn TensorSource,
        name: &str,
        input: usize,
        output: usize,
        kernel: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            linear: Projection::load(
                source,
                name,
                &[kernel as u64, kernel as u64, input as u64],
                output,
                true,
            )?,
            input,
            output,
            kernel,
        })
    }

    fn forward(
        &self,
        run: &mut Run<'_, '_, 'a>,
        x: &[f32],
        side: usize,
        downsample: bool,
    ) -> Result<Vec<f32>, String> {
        let width = self.input * self.kernel * self.kernel;
        let out_side = if downsample { side / 2 } else { side };
        let area = out_side * out_side;
        let stride = if downsample { 2 } else { 1 };
        // Diffusers pads only the right and bottom before a stride-two convolution.
        let pad = if downsample { 0 } else { self.kernel / 2 };
        let tile = run.linear.max_rows();
        let mut out = vec![0.0; self.output * area];
        let mut patches = vec![0.0; tile.min(area) * width];
        let mut projected = vec![0.0; tile.min(area) * self.output];
        for start in (0..area).step_by(tile) {
            let count = (area - start).min(tile);
            let patches = &mut patches[..count * width];
            for_each_chunk_mut(run.pool, patches, width, |i, patch| {
                let pixel = start + i;
                let y = (pixel / out_side * stride) as isize - pad as isize;
                let x0 = (pixel % out_side * stride) as isize - pad as isize;
                for (channel, kernel) in patch
                    .chunks_exact_mut(self.kernel * self.kernel)
                    .enumerate()
                {
                    let plane = &x[channel * side * side..(channel + 1) * side * side];
                    for (j, value) in kernel.iter_mut().enumerate() {
                        let iy = (y + (j / self.kernel) as isize) as usize;
                        let ix = (x0 + (j % self.kernel) as isize) as usize;
                        *value = if iy < side && ix < side {
                            plane[iy * side + ix]
                        } else {
                            0.0
                        };
                    }
                }
            });
            let projected = &mut projected[..count * self.output];
            self.linear.project(run.linear, patches, projected, true)?;
            for (channel, plane) in out.chunks_exact_mut(area).enumerate() {
                for (i, pixel) in plane[start..start + count].iter_mut().enumerate() {
                    *pixel = projected[i * self.output + channel];
                }
            }
        }
        Ok(out)
    }
}

struct Resnet<'a> {
    norm1: Norm,
    conv1: Conv<'a>,
    norm2: Norm,
    conv2: Conv<'a>,
    shortcut: Option<Conv<'a>>,
}

impl<'a> Resnet<'a> {
    fn load(
        source: &'a dyn TensorSource,
        p: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            norm1: Norm::load(source, &format!("{p}.norm1"), input)?,
            conv1: Conv::load(source, &format!("{p}.conv1"), input, output, 3)?,
            norm2: Norm::load(source, &format!("{p}.norm2"), output)?,
            conv2: Conv::load(source, &format!("{p}.conv2"), output, output, 3)?,
            shortcut: (input != output)
                .then(|| Conv::load(source, &format!("{p}.conv_shortcut"), input, output, 1))
                .transpose()?,
        })
    }

    fn bindings<'m>(&'m self, out: &mut Vec<LinearBinding<'m, 'a>>) {
        out.extend([self.conv1.linear.binding(), self.conv2.linear.binding()]);
        out.extend(self.shortcut.iter().map(|conv| conv.linear.binding()));
    }

    fn forward(
        &self,
        run: &mut Run<'_, '_, 'a>,
        x: Vec<f32>,
        side: usize,
    ) -> Result<Vec<f32>, String> {
        if (run.cancelled)() {
            return Err("Kandinsky ImageSR inference cancelled".into());
        }
        let norm = self.norm1.silu(run, &x, side)?;
        let first = self.conv1.forward(run, &norm, side, false)?;
        drop(norm);
        let second = self.norm2.silu(run, &first, side)?;
        drop(first);
        let mut out = self.conv2.forward(run, &second, side, false)?;
        drop(second);
        let residual = match &self.shortcut {
            Some(conv) => conv.forward(run, &x, side, false)?,
            None => x,
        };
        add(&mut out, &residual);
        Ok(out)
    }
}

struct Middle<'a> {
    first: Resnet<'a>,
    last: Resnet<'a>,
    norm: Norm,
    q: Projection<'a>,
    k: Projection<'a>,
    v: Projection<'a>,
    out: Projection<'a>,
}

impl<'a> Middle<'a> {
    fn load(source: &'a dyn TensorSource, prefix: &str) -> Result<Self, String> {
        let channels = MID_CHANNELS;
        let attention = |name| format!("{prefix}.mid_block.attentions.0.{name}");
        let projection =
            |name| Projection::load(source, &attention(name), &[channels as u64], channels, true);
        let resnet = |i| {
            Resnet::load(
                source,
                &format!("{prefix}.mid_block.resnets.{i}"),
                channels,
                channels,
            )
        };
        Ok(Self {
            first: resnet(0)?,
            last: resnet(1)?,
            norm: Norm::load(source, &attention("group_norm"), channels)?,
            q: projection("to_q")?,
            k: projection("to_k")?,
            v: projection("to_v")?,
            out: projection("to_out.0")?,
        })
    }

    fn bindings<'m>(&'m self, out: &mut Vec<LinearBinding<'m, 'a>>) {
        self.first.bindings(out);
        out.extend([&self.q, &self.k, &self.v, &self.out].map(Projection::binding));
        self.last.bindings(out);
    }

    fn forward(
        &self,
        run: &mut Run<'_, '_, 'a>,
        x: Vec<f32>,
        side: usize,
    ) -> Result<Vec<f32>, String> {
        let mut x = self.first.forward(run, x, side)?;
        let area = side * side;
        let mut norm = self.norm.forward(run, &x, side)?;
        round(&mut norm);
        let rows = transpose(&norm, MID_CHANNELS, area);
        drop(norm);
        let q = self.q.forward(run.linear, &rows)?;
        let k = self.k.forward(run.linear, &rows)?;
        let v = self.v.forward(run.linear, &rows)?;
        drop(rows);
        let attended = run.attention.run(&q, &k, &v, 1, MID_CHANNELS)?;
        drop((q, k, v));
        let projected = self.out.forward(run.linear, &attended)?;
        add(&mut x, &transpose(&projected, area, MID_CHANNELS));
        self.last.forward(run, x, side)
    }
}

struct Stage<'a> {
    blocks: Vec<Resnet<'a>>,
    resample: Option<Conv<'a>>,
}

struct Half<'a> {
    input: Conv<'a>,
    stages: Vec<Stage<'a>>,
    middle: Middle<'a>,
    norm: Norm,
    output: Conv<'a>,
}

impl<'a> Half<'a> {
    fn load(source: &'a dyn TensorSource, encode: bool) -> Result<Self, String> {
        let mut channels = BLOCK_OUT_CHANNELS;
        let (name, direction, resamples, blocks, input, output) = if encode {
            (
                "encoder",
                "down",
                "downsamplers",
                LAYERS_PER_BLOCK,
                IMAGE_CHANNELS,
                2 * LATENT_CHANNELS,
            )
        } else {
            channels.reverse();
            (
                "decoder",
                "up",
                "upsamplers",
                LAYERS_PER_BLOCK + 1,
                LATENT_CHANNELS,
                IMAGE_CHANNELS,
            )
        };
        let mut stages = Vec::with_capacity(channels.len());
        let mut stage_input = channels[0];
        for (i, stage_output) in channels.into_iter().enumerate() {
            let p = format!("{name}.{direction}_blocks.{i}");
            let blocks = (0..blocks)
                .map(|j| {
                    Resnet::load(
                        source,
                        &format!("{p}.resnets.{j}"),
                        if j == 0 { stage_input } else { stage_output },
                        stage_output,
                    )
                })
                .collect::<Result<_, _>>()?;
            let resample = (i + 1 < channels.len())
                .then(|| {
                    Conv::load(
                        source,
                        &format!("{p}.{resamples}.0.conv"),
                        stage_output,
                        stage_output,
                        3,
                    )
                })
                .transpose()?;
            stages.push(Stage { blocks, resample });
            stage_input = stage_output;
        }
        Ok(Self {
            input: Conv::load(source, &format!("{name}.conv_in"), input, channels[0], 3)?,
            stages,
            middle: Middle::load(source, name)?,
            norm: Norm::load(source, &format!("{name}.conv_norm_out"), stage_input)?,
            output: Conv::load(source, &format!("{name}.conv_out"), stage_input, output, 3)?,
        })
    }

    fn bindings<'m>(&'m self, out: &mut Vec<LinearBinding<'m, 'a>>) {
        out.extend([self.input.linear.binding(), self.output.linear.binding()]);
        for stage in &self.stages {
            for block in &stage.blocks {
                block.bindings(out);
            }
            out.extend(stage.resample.iter().map(|conv| conv.linear.binding()));
        }
        self.middle.bindings(out);
    }

    fn forward(
        &self,
        run: &mut Run<'_, '_, 'a>,
        x: &[f32],
        encode: bool,
    ) -> Result<Vec<f32>, String> {
        let mut side = if encode { TILE } else { LATENT };
        let mut x = self.input.forward(run, x, side, false)?;
        if !encode {
            x = self.middle.forward(run, x, side)?;
        }
        for (index, stage) in self.stages.iter().enumerate() {
            for block in &stage.blocks {
                if (run.cancelled)() {
                    return Err("Kandinsky ImageSR inference cancelled".into());
                }
                x = block.forward(run, x, side)?;
            }
            if let Some(conv) = &stage.resample {
                if encode {
                    x = conv.forward(run, &x, side, true)?;
                    side /= 2;
                } else {
                    x = upsample(&x, side, run.pool);
                    side *= 2;
                    x = conv.forward(run, &x, side, false)?;
                }
            }
            if encode && index == 0 {
                trace(
                    "vae.encoder.stage0",
                    None,
                    &[x.len() / (side * side), side, side],
                    &x,
                );
            }
        }
        if encode {
            x = self.middle.forward(run, x, side)?;
        }
        let norm = self.norm.silu(run, &x, side)?;
        self.output.forward(run, &norm, side, false)
    }
}

pub(super) struct Run<'r, 'm, 'a> {
    pub linear: &'r mut LinearExecutor<'m, 'a>,
    pub attention: &'r mut Attention<'m>,
    pub pool: &'m ComputePool,
    pub bf16_stats: bool,
    pub cancelled: &'r dyn Fn() -> bool,
}

pub(super) struct Vae<'a> {
    encoder: Half<'a>,
    decoder: Half<'a>,
}

impl<'a> Vae<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        Ok(Self {
            encoder: Half::load(source, true)?,
            decoder: Half::load(source, false)?,
        })
    }

    pub(super) fn bindings(&self) -> Vec<LinearBinding<'_, 'a>> {
        let mut out = Vec::new();
        self.encoder.bindings(&mut out);
        self.decoder.bindings(&mut out);
        out
    }

    pub(super) fn encode(
        &self,
        run: &mut Run<'_, '_, 'a>,
        pixels: &[f32],
    ) -> Result<Vec<f32>, String> {
        let input: Vec<_> = pixels.iter().map(|&p| bf16(p * 2.0 - 1.0)).collect();
        let mut mean = self.encoder.forward(run, &input, true)?;
        mean.truncate(LATENT_CHANNELS * LATENT * LATENT);
        Ok(mean)
    }

    pub(super) fn decode(
        &self,
        run: &mut Run<'_, '_, 'a>,
        latent: &[f32],
    ) -> Result<Vec<f32>, String> {
        self.decoder.forward(run, latent, false)
    }
}

fn add(x: &mut [f32], residual: &[f32]) {
    for (x, &residual) in x.iter_mut().zip(residual) {
        *x = bf16(*x + residual);
    }
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (i, row) in out.chunks_exact_mut(rows).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = x[j * cols + i];
        }
    }
    out
}

fn upsample(x: &[f32], side: usize, pool: &ComputePool) -> Vec<f32> {
    let plane = side * side;
    let mut out = vec![0.0; x.len() * 4];
    for_each_chunk_mut(pool, &mut out, plane * 4, |channel, out| {
        let input = &x[channel * plane..(channel + 1) * plane];
        for (y, row) in out.chunks_exact_mut(2 * side).enumerate() {
            for (x, pair) in row.chunks_exact_mut(2).enumerate() {
                pair.fill(input[y / 2 * side + x]);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ComputePolicy;
    use crate::ops::kernel::{QuantizedTensor, Weight};
    use std::sync::Arc;

    fn pool(threads: usize) -> Arc<ComputePool> {
        Arc::new(ComputePool::new(threads))
    }

    fn norm_output(threads: usize) -> Vec<f32> {
        let pool = pool(threads);
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0],
            n_in: 1,
            n_out: 1,
        });
        let mut linear = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding::weight_only(&weight)],
            1,
            Arc::clone(&pool),
        )
        .unwrap();
        let mut attention = Attention::new(&pool, ComputePolicy::Cpu).unwrap();
        let run = Run {
            linear: &mut linear,
            attention: &mut attention,
            pool: &pool,
            bf16_stats: true,
            cancelled: &|| false,
        };
        let norm = Norm {
            weight: (0..GROUPS)
                .map(|channel| 0.5 + channel as f32 * 0.01)
                .collect(),
            bias: (0..GROUPS).map(|channel| channel as f32 * -0.02).collect(),
        };
        let input: Vec<_> = (0..GROUPS * 4)
            .map(|index| (index as f32 * 0.37).sin() * 1.5)
            .collect();
        norm.forward(&run, &input, 2).unwrap()
    }

    #[test]
    fn group_norm_is_pool_width_independent() {
        let expected = norm_output(1);
        for threads in [3, 8] {
            let actual = norm_output(threads);
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "threads={threads}"
            );
        }
    }

    #[test]
    fn decoder_group_norm_preserves_f32_before_the_next_convolution() {
        let pool = Arc::new(ComputePool::new(1));
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0],
            n_in: 1,
            n_out: 1,
        });
        let mut linear = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding::weight_only(&weight)],
            1,
            Arc::clone(&pool),
        )
        .unwrap();
        let mut attention = Attention::new(&pool, ComputePolicy::Cpu).unwrap();
        let run = Run {
            linear: &mut linear,
            attention: &mut attention,
            pool: &pool,
            bf16_stats: false,
            cancelled: &|| false,
        };
        let norm = Norm {
            weight: vec![0.7; GROUPS],
            bias: vec![-0.2; GROUPS],
        };
        let input: Vec<_> = (0..GROUPS * 4)
            .map(|index| (index as f32 * 0.37).sin() * 1.5)
            .collect();
        let actual = norm.forward(&run, &input, 2).unwrap();
        let expected = group_norm_ncthw(
            &input,
            [GROUPS, 1, 2, 2],
            GROUPS,
            &norm.weight,
            &norm.bias,
            GROUP_NORM_EPS,
        )
        .unwrap();
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(actual
            .iter()
            .any(|value| value.to_bits() != bf16(*value).to_bits()));
    }

    fn conv_output(threads: usize, downsample: bool) -> Vec<f32> {
        let pool = pool(threads);
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: (0..9).map(|index| 0.1 + index as f32 * 0.03).collect(),
            n_in: 9,
            n_out: 1,
        });
        let conv = Conv {
            linear: Projection::from_parts(weight, Some(vec![0.0])),
            input: 1,
            output: 1,
            kernel: 3,
        };
        let mut linear = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding::weight_only(conv.linear.weight())],
            2,
            Arc::clone(&pool),
        )
        .unwrap();
        let mut attention = Attention::new(&pool, ComputePolicy::Cpu).unwrap();
        let mut run = Run {
            linear: &mut linear,
            attention: &mut attention,
            pool: &pool,
            bf16_stats: true,
            cancelled: &|| false,
        };
        let side = if downsample { 6 } else { 5 };
        let input: Vec<_> = (0..side * side)
            .map(|index| (index as f32 * 0.13).sin())
            .collect();
        conv.forward(&mut run, &input, side, downsample).unwrap()
    }

    #[test]
    fn convolution_is_pool_width_independent() {
        for downsample in [false, true] {
            let expected = conv_output(1, downsample);
            for threads in [3, 8] {
                let actual = conv_output(threads, downsample);
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "downsample={downsample} threads={threads}"
                );
            }
        }
    }

    fn upsample_output(threads: usize, channels: usize) -> Vec<f32> {
        let pool = pool(threads);
        let side = 2;
        let input: Vec<_> = (0..channels * side * side)
            .map(|index| index as f32)
            .collect();
        upsample(&input, side, &pool)
    }

    #[test]
    fn upsample_is_pool_width_independent() {
        for channels in [2, 8] {
            let expected = upsample_output(1, channels);
            for threads in [3, 8] {
                let actual = upsample_output(threads, channels);
                assert_eq!(
                    actual
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    expected
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "channels={channels} threads={threads}"
                );
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn encoder_group_norm_matches_the_macos_reference() {
        let pool = Arc::new(ComputePool::new(1));
        let weight = Weight::from_quantized(QuantizedTensor::F32 {
            data: vec![1.0],
            n_in: 1,
            n_out: 1,
        });
        let mut linear = LinearExecutor::new(
            ComputePolicy::Cpu,
            vec![LinearBinding::weight_only(&weight)],
            1,
            Arc::clone(&pool),
        )
        .unwrap();
        let mut attention = Attention::new(&pool, ComputePolicy::Cpu).unwrap();
        let run = Run {
            linear: &mut linear,
            attention: &mut attention,
            pool: &pool,
            bf16_stats: true,
            cancelled: &|| false,
        };
        let norm = Norm {
            weight: vec![1.0; GROUPS],
            bias: vec![0.0; GROUPS],
        };
        let input = [0.25, 1.25, 3.5, 0.03515625].repeat(GROUPS);
        let output = norm.forward(&run, &input, 2).unwrap();
        // BF16 PyTorch GroupNorm on macOS, with one channel per group.
        let expected = [-0.734375, -0.0064086914, 1.6328125, -0.890625];
        for (&value, expected) in output.iter().zip(expected.into_iter().cycle()) {
            assert!((value - expected).abs() < 1e-4, "{value} versus {expected}");
        }
    }
}
