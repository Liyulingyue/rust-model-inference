use super::math::{bf16, floats, for_each_chunk_mut, round, Attention, Projection};
use super::{trace, LATENT, LATENT_CHANNELS, TILE};
use crate::compute::linear::{LinearBinding, LinearExecutor};
use crate::core::tensor::TensorSource;
use crate::ops::{sum_f32, sum_sq_centered_f32};
use crate::ComputePool;

pub(super) const BLOCK_OUT_CHANNELS: [usize; 4] = [128, 256, 512, 512];
pub(super) const MID_CHANNELS: usize = BLOCK_OUT_CHANNELS[BLOCK_OUT_CHANNELS.len() - 1];
pub(super) const LAYERS_PER_BLOCK: usize = 2;
pub(super) const GROUPS: usize = 32;
pub(super) const IMAGE_CHANNELS: usize = 3;
const GROUP_NORM_EPS: f32 = 1e-6;

static CONV_PROFILE: std::sync::Mutex<[u64; 3]> = std::sync::Mutex::new([0; 3]);
static STAGE_PROFILE: std::sync::Mutex<[u64; 5]> = std::sync::Mutex::new([0; 5]);

fn profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_KANDINSKY_PROFILE").is_some())
}

fn conv_profile_add(index: usize, duration: std::time::Duration) {
    if !profile_enabled() {
        return;
    }
    if let Ok(mut guard) = CONV_PROFILE.lock() {
        guard[index] += duration.as_nanos() as u64;
    }
}

fn stage_profile_add(index: usize, duration: std::time::Duration) {
    if !profile_enabled() {
        return;
    }
    if let Ok(mut guard) = STAGE_PROFILE.lock() {
        guard[index] += duration.as_nanos() as u64;
    }
}

pub(super) fn dump_conv_profile(stage: &str) {
    if !profile_enabled() {
        return;
    }
    if let Ok(mut guard) = CONV_PROFILE.lock() {
        let entry = std::mem::take(&mut *guard);
        let ms = |value: u64| value as f64 / 1e6;
        eprintln!(
            "[KANDINSKY-PROFILE] {stage} conv im2col {:.1}ms linear {:.1}ms scatter {:.1}ms",
            ms(entry[0]),
            ms(entry[1]),
            ms(entry[2]),
        );
    }
    if let Ok(mut guard) = STAGE_PROFILE.lock() {
        let entry = std::mem::take(&mut *guard);
        let ms = |value: u64| value as f64 / 1e6;
        eprintln!(
            "[KANDINSKY-PROFILE] {stage} norm {:.1}ms silu_round {:.1}ms add {:.1}ms upsample {:.1}ms transpose {:.1}ms",
            ms(entry[0]),
            ms(entry[1]),
            ms(entry[2]),
            ms(entry[3]),
            ms(entry[4]),
        );
    }
}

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
        if !run.bf16_stats || cfg!(target_os = "macos") {
            // ImageSR 1.2 decodes under BF16 autocast. CUDA, ROCm and MPS keep
            // GroupNorm's output in F32; the next projection or convolution
            // consumes it under BF16 autocast. Encoder BF16 GroupNorm on MPS
            // keeps F32 moments and rounds its output before SiLU.
            let plane = side * side;
            if plane == 0 || x.len() != channels * plane || channels % GROUPS != 0 {
                return Err("Invalid Kandinsky ImageSR GroupNorm geometry".into());
            }
            let group_channels = channels / GROUPS;
            let group_len = group_channels * plane;
            let mut output = vec![0.0; x.len()];
            let pool = run.pool;
            let bf16_stats = run.bf16_stats;
            for_each_chunk_mut(pool, &mut output, group_len, |group, out| {
                let input = &x[group * group_len..(group + 1) * group_len];
                let (mean, variance) = if crate::ops::scalar_mode() {
                    let mut sum = 0.0f32;
                    for &value in input {
                        sum += value;
                    }
                    let mean = sum / group_len as f32;
                    let mut variance = 0.0f32;
                    for &value in input {
                        let centered = value - mean;
                        variance += centered * centered;
                    }
                    (mean, variance / group_len as f32)
                } else {
                    let mean = (sum_f32(input) / group_len as f64) as f32;
                    (
                        mean,
                        (sum_sq_centered_f32(input, mean) / group_len as f64) as f32,
                    )
                };
                let inverse = 1.0 / (variance + GROUP_NORM_EPS).sqrt();
                for (channel_offset, dst) in out.chunks_exact_mut(plane).enumerate() {
                    let channel = group * group_channels + channel_offset;
                    let src = &input[channel_offset * plane..(channel_offset + 1) * plane];
                    for (out, &value) in dst.iter_mut().zip(src) {
                        *out = (value - mean) * inverse * self.weight[channel] + self.bias[channel];
                    }
                }
                if bf16_stats {
                    round(out);
                }
            });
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
        let stage = profile_enabled().then(std::time::Instant::now);
        let mut out = self.forward(run, x, side)?;
        if let Some(stage) = stage {
            stage_profile_add(0, stage.elapsed());
        }
        let stage = profile_enabled().then(std::time::Instant::now);
        for_each_chunk_mut(run.pool, &mut out, 16 * 1024, |_, chunk| {
            crate::ops::silu_inplace(chunk);
        });
        for_each_chunk_mut(run.pool, &mut out, 16 * 1024, |_, chunk| round(chunk));
        if let Some(stage) = stage {
            stage_profile_add(1, stage.elapsed());
        }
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
            let stage = profile_enabled().then(std::time::Instant::now);
            for_each_chunk_mut(run.pool, patches, width, |i, patch| {
                let pixel = start + i;
                let row = pixel / out_side;
                let col = pixel - row * out_side;
                let y = (row * stride) as isize - pad as isize;
                let x0 = (col * stride) as isize - pad as isize;
                fill_conv_patch(patch, x, side, self.input, self.kernel, y, x0);
            });
            if let Some(stage) = stage {
                conv_profile_add(0, stage.elapsed());
            }
            let projected = &mut projected[..count * self.output];
            let stage = profile_enabled().then(std::time::Instant::now);
            self.linear.project(run.linear, patches, projected, true)?;
            if let Some(stage) = stage {
                conv_profile_add(1, stage.elapsed());
            }
            let stage = profile_enabled().then(std::time::Instant::now);
            for_each_chunk_mut(run.pool, &mut out, area, |channel, plane| {
                for (i, pixel) in plane[start..start + count].iter_mut().enumerate() {
                    *pixel = projected[i * self.output + channel];
                }
            });
            if let Some(stage) = stage {
                conv_profile_add(2, stage.elapsed());
            }
        }
        Ok(out)
    }
}

fn fill_conv_patch(
    patch: &mut [f32],
    x: &[f32],
    side: usize,
    channels: usize,
    kernel: usize,
    y: isize,
    x0: isize,
) {
    match kernel {
        1 => fill_conv_patch_1(patch, x, side, channels, y, x0),
        3 => fill_conv_patch_3(patch, x, side, channels, y, x0),
        _ => fill_conv_patch_generic(patch, x, side, channels, kernel, y, x0),
    }
}

fn fill_conv_patch_1(
    patch: &mut [f32],
    x: &[f32],
    side: usize,
    channels: usize,
    y: isize,
    x0: isize,
) {
    debug_assert_eq!(patch.len(), channels);
    let plane = side * side;
    if y < 0 || x0 < 0 || y as usize >= side || x0 as usize >= side {
        patch.fill(0.0);
        return;
    }
    let offset = y as usize * side + x0 as usize;
    for (channel, value) in patch.iter_mut().enumerate() {
        *value = x[channel * plane + offset];
    }
}

fn fill_conv_patch_3(
    patch: &mut [f32],
    x: &[f32],
    side: usize,
    channels: usize,
    y: isize,
    x0: isize,
) {
    debug_assert_eq!(patch.len(), channels * 9);
    let plane = side * side;
    // The bounds of the nine taps depend only on the pixel, not on the
    // channel; computing them once removes two divisions per tap.
    let mut offsets = [plane; 9];
    for ky in 0..3 {
        let iy = y + ky as isize;
        if iy < 0 || iy as usize >= side {
            continue;
        }
        for kx in 0..3 {
            let ix = x0 + kx as isize;
            if ix < 0 || ix as usize >= side {
                continue;
            }
            offsets[ky * 3 + kx] = iy as usize * side + ix as usize;
        }
    }
    for (channel, dst) in patch.chunks_exact_mut(9).enumerate() {
        let plane = &x[channel * plane..(channel + 1) * plane];
        for (value, &offset) in dst.iter_mut().zip(&offsets) {
            *value = if offset < plane.len() {
                plane[offset]
            } else {
                0.0
            };
        }
    }
}

fn fill_conv_patch_generic(
    patch: &mut [f32],
    x: &[f32],
    side: usize,
    channels: usize,
    kernel: usize,
    y: isize,
    x0: isize,
) {
    debug_assert_eq!(patch.len(), channels * kernel * kernel);
    let plane = side * side;
    for (channel, dst) in patch.chunks_exact_mut(kernel * kernel).enumerate() {
        let source = &x[channel * plane..(channel + 1) * plane];
        for (j, value) in dst.iter_mut().enumerate() {
            let iy = y + (j / kernel) as isize;
            let ix = x0 + (j % kernel) as isize;
            *value = if iy >= 0 && ix >= 0 && (iy as usize) < side && (ix as usize) < side {
                source[iy as usize * side + ix as usize]
            } else {
                0.0
            };
        }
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
        let pool = run.pool;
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
        let stage = profile_enabled().then(std::time::Instant::now);
        add(pool, &mut out, &residual);
        if let Some(stage) = stage {
            stage_profile_add(2, stage.elapsed());
        }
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
        let pool = run.pool;
        let mut x = self.first.forward(run, x, side)?;
        let area = side * side;
        let mut norm = self.norm.forward(run, &x, side)?;
        for_each_chunk_mut(pool, &mut norm, 16 * 1024, |_, chunk| round(chunk));
        let stage = profile_enabled().then(std::time::Instant::now);
        let rows = transpose(pool, &norm, MID_CHANNELS, area);
        if let Some(stage) = stage {
            stage_profile_add(4, stage.elapsed());
        }
        drop(norm);
        let [q, k, v] = Projection::forward3([&self.q, &self.k, &self.v], run.linear, &rows)?;
        drop(rows);
        let attended = run.attention.run(&q, &k, &v, 1, MID_CHANNELS)?;
        drop((q, k, v));
        let projected = self.out.forward(run.linear, &attended)?;
        let stage = profile_enabled().then(std::time::Instant::now);
        add(
            pool,
            &mut x,
            &transpose(pool, &projected, area, MID_CHANNELS),
        );
        if let Some(stage) = stage {
            stage_profile_add(2, stage.elapsed());
        }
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
                    let stage = profile_enabled().then(std::time::Instant::now);
                    x = upsample(&x, side, run.pool);
                    if let Some(stage) = stage {
                        stage_profile_add(3, stage.elapsed());
                    }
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

fn add(pool: &ComputePool, x: &mut [f32], residual: &[f32]) {
    const CHUNK: usize = 16 * 1024;
    for_each_chunk_mut(pool, x, CHUNK, |chunk_index, chunk| {
        let start = chunk_index * CHUNK;
        let len = chunk.len();
        for (value, &residual) in chunk.iter_mut().zip(&residual[start..start + len]) {
            *value = bf16(*value + residual);
        }
    });
}

fn transpose(pool: &ComputePool, x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for_each_chunk_mut(pool, &mut out, rows, |i, row| {
        for (j, value) in row.iter_mut().enumerate() {
            *value = x[j * cols + i];
        }
    });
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
    use crate::ops::nn::group_norm_ncthw;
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

    #[test]
    fn specialized_im2col_matches_the_reference_formula() {
        for side in [1usize, 2, 5, 17] {
            for channels in [1usize, 3, 8] {
                let input: Vec<f32> = (0..channels * side * side)
                    .map(|index| (index as f32 * 0.37).sin())
                    .collect();
                for kernel in [1usize, 3] {
                    for downsample in [false, true] {
                        let out_side = if downsample { side / 2 } else { side };
                        if out_side == 0 {
                            continue;
                        }
                        let stride = if downsample { 2 } else { 1 };
                        let pad = if downsample { 0 } else { kernel / 2 };
                        for pixel in 0..out_side * out_side {
                            let row = pixel / out_side;
                            let col = pixel % out_side;
                            let y = (row * stride) as isize - pad as isize;
                            let x0 = (col * stride) as isize - pad as isize;
                            let mut actual = vec![0.0; channels * kernel * kernel];
                            fill_conv_patch(&mut actual, &input, side, channels, kernel, y, x0);
                            let mut expected = vec![0.0; channels * kernel * kernel];
                            for (channel, dst) in
                                expected.chunks_exact_mut(kernel * kernel).enumerate()
                            {
                                let plane =
                                    &input[channel * side * side..(channel + 1) * side * side];
                                for (j, value) in dst.iter_mut().enumerate() {
                                    let iy = y + (j / kernel) as isize;
                                    let ix = x0 + (j % kernel) as isize;
                                    *value = if iy >= 0
                                        && ix >= 0
                                        && (iy as usize) < side
                                        && (ix as usize) < side
                                    {
                                        plane[iy as usize * side + ix as usize]
                                    } else {
                                        0.0
                                    };
                                }
                            }
                            assert_eq!(
                                actual, expected,
                                "side={side} channels={channels} kernel={kernel} downsample={downsample} pixel={pixel}"
                            );
                        }
                    }
                }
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
