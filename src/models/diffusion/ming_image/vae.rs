use crate::core::tensor::{require_tensor_type, GGMLType, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{PreparedRows, QuantizedTensor, Weight};
use crate::ops::nn::{attention_on_cpu, checked_len, AttentionSpec};
use crate::ops::{bf16_to_f32, f16_to_f32, silu_inplace, sum_sq_f32, vec_add_into};
use std::borrow::Cow;
use std::sync::Mutex;

const IMAGE_CHANNELS: usize = 4;
const LATENT_CHANNELS: usize = 16;
const CHANNELS: [usize; 4] = [96, 192, 384, 384];
const SPATIAL_SCALE: usize = 8;
const LATENT_SCALE: f32 = 8.0064;
const PATCH_BATCH: usize = 2048;
const FLOAT_TYPES: &[GGMLType] = &[GGMLType::BF16, GGMLType::F16, GGMLType::F32];

pub(super) struct Vae<'a> {
    encoder_in: Conv<'a>,
    encoder_stages: Vec<Stage<'a>>,
    encoder_mid: Mid<'a>,
    encoder_out: (Vec<f32>, Conv<'a>),
    quant: Conv<'a>,
    post_quant: Conv<'a>,
    decoder_in: Conv<'a>,
    decoder_mid: Mid<'a>,
    decoder_stages: Vec<Stage<'a>>,
    decoder_out: (Vec<f32>, Conv<'a>),
}

impl<'a> Vae<'a> {
    pub(super) fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        let [base, _, _, mid] = CHANNELS;
        let mut encoder_stages = Vec::with_capacity(CHANNELS.len());
        let mut channels = base;
        for (index, output) in CHANNELS.into_iter().enumerate() {
            let prefix = format!("encoder.down_blocks.{}", index * 3);
            let residuals = vec![
                Residual::load(source, &prefix, channels, output)?,
                Residual::load(
                    source,
                    &format!("encoder.down_blocks.{}", index * 3 + 1),
                    output,
                    output,
                )?,
            ];
            let resample = (index + 1 < CHANNELS.len())
                .then(|| {
                    Conv::load(
                        source,
                        &format!("encoder.down_blocks.{}.resample.1", index * 3 + 2),
                        output,
                        output,
                        Kernel::Downsample,
                    )
                })
                .transpose()?;
            encoder_stages.push(Stage {
                residuals,
                resample,
            });
            channels = output;
        }

        let mut decoder_stages = Vec::with_capacity(CHANNELS.len());
        let mut channels = mid;
        for (index, output) in CHANNELS.into_iter().rev().enumerate() {
            let prefix = format!("decoder.up_blocks.{index}");
            let mut residuals = Vec::with_capacity(3);
            for layer in 0..3 {
                let name = format!("{prefix}.resnets.{layer}");
                residuals.push(Residual::load(source, &name, channels, output)?);
                channels = output;
            }
            let resample = (index + 1 < CHANNELS.len())
                .then(|| {
                    Conv::load(
                        source,
                        &format!("{prefix}.upsamplers.0.resample.1"),
                        output,
                        output / 2,
                        Kernel::Upsample,
                    )
                })
                .transpose()?;
            decoder_stages.push(Stage {
                residuals,
                resample,
            });
            channels = output / 2;
        }

        let moments = 2 * LATENT_CHANNELS;
        Ok(Self {
            encoder_in: Conv::load(
                source,
                "encoder.conv_in",
                IMAGE_CHANNELS,
                base,
                Kernel::Causal,
            )?,
            encoder_stages,
            encoder_mid: Mid::load(source, "encoder.mid_block", mid)?,
            encoder_out: (
                load_norm(source, "encoder.norm_out", mid, true)?,
                Conv::load(source, "encoder.conv_out", mid, moments, Kernel::Causal)?,
            ),
            quant: Conv::load(source, "quant_conv", moments, moments, Kernel::Pointwise3d)?,
            post_quant: Conv::load(
                source,
                "post_quant_conv",
                LATENT_CHANNELS,
                LATENT_CHANNELS,
                Kernel::Pointwise3d,
            )?,
            decoder_in: Conv::load(
                source,
                "decoder.conv_in",
                LATENT_CHANNELS,
                mid,
                Kernel::Causal,
            )?,
            decoder_mid: Mid::load(source, "decoder.mid_block", mid)?,
            decoder_stages,
            decoder_out: (
                load_norm(source, "decoder.norm_out", base, true)?,
                Conv::load(
                    source,
                    "decoder.conv_out",
                    base,
                    IMAGE_CHANNELS,
                    Kernel::Causal,
                )?,
            ),
        })
    }

    pub(super) fn encode(
        &self,
        pool: &ComputePool,
        image: &[f32],
        shape: [usize; 2],
    ) -> Result<Vec<f32>, String> {
        if shape.iter().any(|&size| size < SPATIAL_SCALE) {
            return Err("Ming Image VAE input must be at least 8×8".into());
        }
        let mut x = self
            .encoder_in
            .forward(pool, &Map::from_planar(image, IMAGE_CHANNELS, shape)?)?;
        for stage in &self.encoder_stages {
            x = stage.forward(pool, x)?;
        }
        x = self.encoder_mid.forward(pool, x)?;
        x.normalize(&self.encoder_out.0);
        silu_inplace(&mut x.data);
        x = self.encoder_out.1.forward(pool, &x)?;
        x = self.quant.forward(pool, &x)?;

        let mut mean = x.to_planar(LATENT_CHANNELS);
        for value in &mut mean {
            *value *= LATENT_SCALE;
        }
        #[cfg(feature = "parity-trace")]
        super::trace(
            "vae.encoder.mean",
            &mean,
            &[LATENT_CHANNELS, x.shape[0], x.shape[1]],
        )?;
        Ok(mean)
    }

    pub(super) fn decode(
        &self,
        pool: &ComputePool,
        latent: &[f32],
        shape: [usize; 2],
    ) -> Result<Vec<f32>, String> {
        let mut x = Map::from_planar(latent, LATENT_CHANNELS, shape)?;
        for value in &mut x.data {
            *value /= LATENT_SCALE;
        }
        x = self.post_quant.forward(pool, &x)?;
        #[cfg(feature = "parity-trace")]
        if std::env::var_os("RMI_MING_TRACE_DIR").is_some() {
            super::trace(
                "vae.decoder.post_quant",
                &x.to_planar(LATENT_CHANNELS),
                &[LATENT_CHANNELS, x.shape[0], x.shape[1]],
            )?;
        }
        x = self.decoder_in.forward(pool, &x)?;
        x = self.decoder_mid.forward(pool, x)?;
        for stage in &self.decoder_stages {
            x = stage.forward(pool, x)?;
        }
        x.normalize(&self.decoder_out.0);
        silu_inplace(&mut x.data);
        x = self.decoder_out.1.forward(pool, &x)?;
        let output = x.to_planar(IMAGE_CHANNELS);
        #[cfg(feature = "parity-trace")]
        super::trace(
            "vae.decoder.output",
            &output,
            &[IMAGE_CHANNELS, x.shape[0], x.shape[1]],
        )?;
        Ok(output)
    }
}

#[derive(Clone)]
struct Map {
    data: Vec<f32>,
    shape: [usize; 2],
    channels: usize,
}

impl Map {
    fn from_planar(data: &[f32], channels: usize, shape: [usize; 2]) -> Result<Self, String> {
        let positions = checked_len("Ming Image VAE spatial shape", &shape)?;
        if data.len() != checked_len("Ming Image VAE input", &[channels, positions])?
            || data.iter().any(|value| !value.is_finite())
        {
            return Err("Invalid Ming Image VAE input".into());
        }
        let mut interleaved = vec![0.0; data.len()];
        for (position, row) in interleaved.chunks_exact_mut(channels).enumerate() {
            for (channel, value) in row.iter_mut().enumerate() {
                *value = data[channel * positions + position];
            }
        }
        Ok(Self {
            data: interleaved,
            shape,
            channels,
        })
    }

    fn to_planar(&self, channels: usize) -> Vec<f32> {
        let positions = self.data.len() / self.channels;
        let mut data = Vec::with_capacity(channels * positions);
        for channel in 0..channels {
            data.extend(
                self.data
                    .chunks_exact(self.channels)
                    .map(|row| row[channel]),
            );
        }
        data
    }

    fn normalize(&mut self, gamma: &[f32]) {
        let scale = (self.channels as f32).sqrt();
        for row in self.data.chunks_exact_mut(self.channels) {
            // The checkpoint uses torch.nn.functional.normalize along channels.
            let norm = (sum_sq_f32(row) as f32).sqrt().max(1.0e-12);
            for (value, &gain) in row.iter_mut().zip(gamma) {
                *value = (*value / norm) * scale * gain;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Kernel {
    Pointwise2d,
    Pointwise3d,
    Causal,
    Downsample,
    Upsample,
}

impl Kernel {
    fn shape(self) -> (usize, Option<usize>) {
        match self {
            Self::Pointwise2d => (1, None),
            Self::Pointwise3d => (1, Some(1)),
            Self::Causal => (3, Some(3)),
            Self::Downsample | Self::Upsample => (3, None),
        }
    }
}

struct Conv<'a> {
    bytes: Cow<'a, [u8]>,
    ty: GGMLType,
    input_channels: usize,
    bias: Vec<f32>,
    kernel: Kernel,
}

impl<'a> Conv<'a> {
    fn load(
        source: &'a dyn TensorSource,
        name: &str,
        input_channels: usize,
        output_channels: usize,
        kernel: Kernel,
    ) -> Result<Self, String> {
        let (width, temporal) = kernel.shape();
        let mut dims = vec![width as u64; 2];
        dims.extend(temporal.map(|size| size as u64));
        dims.extend([input_channels as u64, output_channels as u64]);
        let key = format!("{name}.weight");
        let (raw, ty) = tensor(source, &key, &dims)?;
        let bytes = if width == 1 {
            Cow::Borrowed(raw)
        } else {
            let element_bytes = ty.type_traits().1;
            let spatial = width * width;
            let frames = temporal.unwrap_or(1);
            let mut packed =
                Vec::with_capacity(output_channels * input_channels * spatial * element_bytes);
            for output in 0..output_channels {
                for point in 0..spatial {
                    for input in 0..input_channels {
                        // Only the last temporal tap overlaps the first frame.
                        let index =
                            ((output * input_channels + input + 1) * frames - 1) * spatial + point;
                        let start = index * element_bytes;
                        packed.extend_from_slice(&raw[start..start + element_bytes]);
                    }
                }
            }
            Cow::Owned(packed)
        };
        let bias = values(source, &format!("{name}.bias"), &[output_channels as u64])?;
        Ok(Self {
            bytes,
            ty,
            input_channels,
            bias,
            kernel,
        })
    }

    fn forward(&self, pool: &ComputePool, image: &Map) -> Result<Map, String> {
        debug_assert_eq!(image.channels, self.input_channels);
        let (width, _) = self.kernel.shape();
        let [height, image_width] = image.shape;
        let (shape, grid, stride, padding, upscale) = match self.kernel {
            Kernel::Downsample => ([height / 2, image_width / 2], image.shape, 2, 0, 1),
            Kernel::Upsample => {
                let shape = [
                    checked_len("Ming Image VAE upsample height", &[height, 2])?,
                    checked_len("Ming Image VAE upsample width", &[image_width, 2])?,
                ];
                (shape, shape, 1, 1, 2)
            }
            _ => (image.shape, image.shape, 1, width / 2, 1),
        };
        let positions = checked_len("Ming Image VAE convolution output", &shape)?;
        let n_in = width * width * self.input_channels;
        let n_out = self.bias.len();
        #[cfg(feature = "vulkan")]
        if let Some(output) =
            self.device_convolution(image, shape, width, stride, padding, upscale)?
        {
            return Ok(output);
        }
        let _cpu = crate::compute::ComputePolicy::Cpu.enter_legacy_scope();
        let weight = if self.ty == GGMLType::F32 {
            Weight::from_f32_bytes(&self.bytes, n_in, n_out)
                .ok_or("Invalid Ming Image VAE F32 weight bytes")?
        } else {
            Weight::from_quantized(QuantizedTensor::from_bytes(
                &self.bytes,
                self.ty,
                n_in,
                n_out,
            ))
        };
        let batch = PATCH_BATCH.min(positions);
        let mut prepared = PreparedRows::new(batch, n_in);
        let mut patches = if width == 1 {
            Vec::new()
        } else {
            vec![0.0; batch * n_in]
        };
        let mut data =
            vec![0.0; checked_len("Ming Image VAE convolution output", &[positions, n_out])?];
        for (tile, output) in data.chunks_mut(batch * n_out).enumerate() {
            let start = tile * batch;
            let rows = output.len() / n_out;
            let input = if width == 1 {
                &image.data[start * n_in..(start + rows) * n_in]
            } else {
                let patches = &mut patches[..rows * n_in];
                patches.fill(0.0);
                for (offset, patch) in patches.chunks_exact_mut(n_in).enumerate() {
                    let position = start + offset;
                    let y = position / shape[1] * stride;
                    let x = position % shape[1] * stride;
                    for ky in 0..width {
                        let Some(iy) = (y + ky).checked_sub(padding).filter(|&iy| iy < grid[0])
                        else {
                            continue;
                        };
                        for kx in 0..width {
                            let Some(ix) = (x + kx).checked_sub(padding).filter(|&ix| ix < grid[1])
                            else {
                                continue;
                            };
                            let pixel =
                                (iy / upscale * image_width + ix / upscale) * self.input_channels;
                            let tap = (ky * width + kx) * self.input_channels;
                            patch[tap..tap + self.input_channels]
                                .copy_from_slice(&image.data[pixel..pixel + self.input_channels]);
                        }
                    }
                }
                patches
            };
            prepared.prepare(input, rows, n_in, false, false)?;
            prepared.matmul(&weight, input, output, pool)?;
            for row in output.chunks_exact_mut(n_out) {
                vec_add_into(&self.bias, row);
            }
        }
        Ok(Map {
            data,
            shape,
            channels: n_out,
        })
    }
    #[cfg(feature = "vulkan")]
    fn device_convolution(
        &self,
        image: &Map,
        output_shape: [usize; 2],
        kernel: usize,
        stride: usize,
        padding: usize,
        upscale: usize,
    ) -> Result<Option<Map>, String> {
        use crate::compute::{ComputePolicy, UsedBackend};
        use crate::ops::nn::Conv3dSpec;

        let policy = ComputePolicy::legacy();
        if policy == ComputePolicy::Cpu {
            return Ok(None);
        }
        let [height, width] = image.shape;
        let [oh, ow] = output_shape;
        let out_channels = self.bias.len();
        let in_channels = self.input_channels;
        let tail_pad = usize::from(matches!(self.kernel, Kernel::Downsample));
        let [height_in, width_in] = [height * upscale + tail_pad, width * upscale + tail_pad];
        let input_len = checked_len(
            "Ming Image VAE device input",
            &[in_channels, height_in, width_in],
        )?;
        let output_len = checked_len("Ming Image VAE device output", &[out_channels, oh, ow])?;
        let weight_len = checked_len(
            "Ming Image VAE device weights",
            &[out_channels, in_channels, kernel, kernel],
        )?;
        let Some(context) = policy.context().map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let mut device = match crate::vulkan::ops::Conv3dRuntime::new(
            context,
            [input_len, weight_len, output_len, out_channels],
        ) {
            Ok(device) => device,
            Err(error) => {
                log::debug!("Ming Image VAE convolution CPU fallback: {error}");
                return Ok(None);
            }
        };
        let mut input = vec![0.0; input_len];
        for (channel, plane) in input.chunks_exact_mut(height_in * width_in).enumerate() {
            for y in 0..height * upscale {
                for x in 0..width * upscale {
                    plane[y * width_in + x] =
                        image.data[((y / upscale) * width + x / upscale) * in_channels + channel];
                }
            }
        }
        let mut weight = vec![0.0; weight_len];
        let element_size = self.ty.type_traits().1;
        for out in 0..out_channels {
            for tap in 0..kernel * kernel {
                for channel in 0..in_channels {
                    let index =
                        ((out * kernel * kernel + tap) * in_channels + channel) * element_size;
                    let value = &self.bytes[index..index + element_size];
                    weight[(out * in_channels + channel) * kernel * kernel + tap] =
                        if self.ty == GGMLType::F32 {
                            f32::from_le_bytes(value.try_into().unwrap())
                        } else {
                            let value = u16::from_le_bytes(value.try_into().unwrap());
                            if self.ty == GGMLType::BF16 {
                                bf16_to_f32(value)
                            } else {
                                f16_to_f32(value)
                            }
                        };
                }
            }
        }
        let mut planar = vec![0.0; output_len];
        let input_shape = [in_channels, 1, height_in, width_in];
        let output_dims = [out_channels, 1, oh, ow];
        let weight_shape = [out_channels, in_channels, 1, kernel, kernel];
        let spec = Conv3dSpec {
            stride: [1, stride, stride],
            padding: [0, padding, padding],
            ..Conv3dSpec::default()
        };
        if let Err(error) = device.forward(
            &input,
            &weight,
            Some(&self.bias),
            &mut planar,
            input_shape,
            weight_shape,
            output_dims,
            spec,
        ) {
            log::debug!("Ming Image VAE convolution CPU fallback: {error}");
            return Ok(None);
        }
        if planar.iter().any(|value| !value.is_finite()) {
            return Ok(None);
        }

        // Check one position in each output channel before accepting the device plane.
        let pixels = oh * ow;
        for (channel, plane) in planar.chunks_exact(pixels).enumerate() {
            let position = channel.wrapping_mul(1_048_573) % pixels;
            let y = position / ow * stride;
            let x = position % ow * stride;
            let mut expected = f64::from(self.bias[channel]);
            for c in 0..in_channels {
                for ky in 0..kernel {
                    for kx in 0..kernel {
                        let Some(iy) = (y + ky).checked_sub(padding).filter(|&i| i < height_in)
                        else {
                            continue;
                        };
                        let Some(ix) = (x + kx).checked_sub(padding).filter(|&i| i < width_in)
                        else {
                            continue;
                        };
                        let value = input[(c * height_in + iy) * width_in + ix];
                        let coeff =
                            weight[((channel * in_channels + c) * kernel + ky) * kernel + kx];
                        expected += f64::from(value) * f64::from(coeff);
                    }
                }
            }
            if (f64::from(plane[position]) - expected).abs() > 2e-4 * expected.abs().max(1.0) {
                log::info!("Ming Image VAE device convolution failed its CPU sample");
                return Ok(None);
            }
        }

        policy.trace("ming_vae_conv", UsedBackend::Vulkan, pixels);
        Map::from_planar(&planar, out_channels, output_shape).map(Some)
    }
}

struct Residual<'a> {
    norm1: Vec<f32>,
    conv1: Conv<'a>,
    norm2: Vec<f32>,
    conv2: Conv<'a>,
    shortcut: Option<Conv<'a>>,
}

impl<'a> Residual<'a> {
    fn load(
        source: &'a dyn TensorSource,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            norm1: load_norm(source, &format!("{name}.norm1"), input, true)?,
            conv1: Conv::load(
                source,
                &format!("{name}.conv1"),
                input,
                output,
                Kernel::Causal,
            )?,
            norm2: load_norm(source, &format!("{name}.norm2"), output, true)?,
            conv2: Conv::load(
                source,
                &format!("{name}.conv2"),
                output,
                output,
                Kernel::Causal,
            )?,
            shortcut: (input != output)
                .then(|| {
                    Conv::load(
                        source,
                        &format!("{name}.conv_shortcut"),
                        input,
                        output,
                        Kernel::Pointwise3d,
                    )
                })
                .transpose()?,
        })
    }

    fn forward(&self, pool: &ComputePool, input: Map) -> Result<Map, String> {
        let (mut x, skip) = match &self.shortcut {
            Some(conv) => {
                let skip = conv.forward(pool, &input)?;
                (input, skip)
            }
            None => (input.clone(), input),
        };
        x.normalize(&self.norm1);
        silu_inplace(&mut x.data);
        x = self.conv1.forward(pool, &x)?;
        x.normalize(&self.norm2);
        silu_inplace(&mut x.data);
        x = self.conv2.forward(pool, &x)?;
        vec_add_into(&skip.data, &mut x.data);
        Ok(x)
    }
}

struct Stage<'a> {
    residuals: Vec<Residual<'a>>,
    resample: Option<Conv<'a>>,
}

impl Stage<'_> {
    fn forward(&self, pool: &ComputePool, mut x: Map) -> Result<Map, String> {
        for residual in &self.residuals {
            x = residual.forward(pool, x)?;
        }
        // The temporal resamplers initialize their caches on the first frame.
        if let Some(resample) = &self.resample {
            x = resample.forward(pool, &x)?;
        }
        Ok(x)
    }
}

struct Mid<'a> {
    before_attention: Residual<'a>,
    norm: Vec<f32>,
    qkv: Conv<'a>,
    projection: Conv<'a>,
    after_attention: Residual<'a>,
}

impl<'a> Mid<'a> {
    fn load(source: &'a dyn TensorSource, name: &str, channels: usize) -> Result<Self, String> {
        let attention = format!("{name}.attentions.0");
        Ok(Self {
            before_attention: Residual::load(
                source,
                &format!("{name}.resnets.0"),
                channels,
                channels,
            )?,
            norm: load_norm(source, &format!("{attention}.norm"), channels, false)?,
            qkv: Conv::load(
                source,
                &format!("{attention}.to_qkv"),
                channels,
                channels * 3,
                Kernel::Pointwise2d,
            )?,
            projection: Conv::load(
                source,
                &format!("{attention}.proj"),
                channels,
                channels,
                Kernel::Pointwise2d,
            )?,
            after_attention: Residual::load(
                source,
                &format!("{name}.resnets.1"),
                channels,
                channels,
            )?,
        })
    }

    fn forward(&self, pool: &ComputePool, x: Map) -> Result<Map, String> {
        let x = self.before_attention.forward(pool, x)?;
        let channels = x.channels;
        let mut normed = x.clone();
        normed.normalize(&self.norm);
        let qkv = self.qkv.forward(pool, &normed)?;
        drop(normed);
        let [mut query, mut key, mut value]: [Vec<_>; 3] =
            std::array::from_fn(|_| Vec::with_capacity(x.data.len()));
        for row in qkv.data.chunks_exact(3 * channels) {
            query.extend_from_slice(&row[..channels]);
            key.extend_from_slice(&row[channels..2 * channels]);
            value.extend_from_slice(&row[2 * channels..]);
        }
        drop(qkv);
        let positions = query.len() / channels;
        let spec = AttentionSpec {
            query_tokens: positions,
            key_tokens: positions,
            query_heads: 1,
            key_value_heads: 1,
            head_dim: channels,
            causal: false,
            scale: (channels as f32).sqrt().recip(),
        };
        let parts: Vec<_> = (0..pool.n_threads()).map(|_| Mutex::new(None)).collect();
        pool.compute(|thread, threads| {
            let rows = positions.div_ceil(threads);
            let start = thread * rows;
            let end = (start + rows).min(positions);
            if start < end {
                let result = attention_on_cpu(
                    &query[start * channels..end * channels],
                    &key,
                    &value,
                    AttentionSpec {
                        query_tokens: end - start,
                        ..spec
                    },
                );
                *parts[thread].lock().unwrap() = Some(result);
            }
        });
        let mut data = Vec::with_capacity(x.data.len());
        for part in parts {
            if let Some(part) = part.into_inner().unwrap() {
                data.extend(part?);
            }
        }
        let mut output = self.projection.forward(
            pool,
            &Map {
                data,
                shape: x.shape,
                channels,
            },
        )?;
        vec_add_into(&x.data, &mut output.data);
        self.after_attention.forward(pool, output)
    }
}

fn load_norm(
    source: &dyn TensorSource,
    name: &str,
    channels: usize,
    time: bool,
) -> Result<Vec<f32>, String> {
    let shape = [1, 1, 1, channels as u64];
    values(
        source,
        &format!("{name}.gamma"),
        if time { &shape } else { &shape[1..] },
    )
}

fn tensor<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    dims: &[u64],
) -> Result<(&'a [u8], GGMLType), String> {
    let ty = require_tensor_type(source, name, dims, FLOAT_TYPES)?;
    let data = source
        .tensor_slice(name)
        .ok_or_else(|| format!("Missing tensor data: {name}"))?;
    Ok((data, ty))
}

fn values(source: &dyn TensorSource, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let (bytes, ty) = tensor(source, name, dims)?;
    Ok(match ty {
        GGMLType::F32 => bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
            .collect(),
        GGMLType::BF16 | GGMLType::F16 => {
            let convert = if ty == GGMLType::BF16 {
                bf16_to_f32
            } else {
                f16_to_f32
            };
            bytes
                .chunks_exact(2)
                .map(|value| convert(u16::from_le_bytes(value.try_into().unwrap())))
                .collect()
        }
        _ => unreachable!("tensor type validated above"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::tensor::{MetaValue, TensorInfo};
    use std::collections::HashMap;

    #[derive(Default)]
    struct Source(HashMap<String, (TensorInfo, Vec<u8>)>);

    impl Source {
        fn insert(&mut self, name: &str, dims: &[u64], values: &[f32]) {
            let info = TensorInfo {
                name: name.into(),
                dims: dims.to_vec(),
                ggml_type: GGMLType::BF16,
                offset: 0,
            };
            let bytes = values
                .iter()
                .flat_map(|&value| half::bf16::from_f32(value).to_bits().to_le_bytes())
                .collect();
            self.0.insert(name.into(), (info, bytes));
        }
    }

    impl TensorSource for Source {
        fn metadata(&self, _: &str) -> Option<&MetaValue> {
            None
        }

        fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
            self.0.get(name).map(|(info, _)| info)
        }

        fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
            self.0.get(name).map(|(_, bytes)| bytes.as_slice())
        }
    }

    #[test]
    fn causal_first_frame_uses_last_temporal_slice_for_each_channel() {
        let mut source = Source::default();
        let mut weight = vec![1000.0; 2 * 3 * 3 * 3];
        for channel in weight.chunks_exact_mut(27) {
            channel[18..].fill(0.0);
        }
        weight[21] = 3.0;
        weight[22] = 2.0;
        weight[49] = 5.0;
        source.insert("conv.weight", &[3, 3, 3, 2, 1], &weight);
        source.insert("conv.bias", &[1], &[0.5]);
        let conv = Conv::load(&source, "conv", 2, 1, Kernel::Causal).unwrap();
        let image = Map::from_planar(&[1.0, 2.0, 10.0, 20.0], 2, [1, 2]).unwrap();
        let result = conv.forward(&ComputePool::new(2), &image).unwrap();
        assert_eq!(result.shape, [1, 2]);
        assert_eq!(result.to_planar(1), [52.5, 107.5]);
    }

    #[test]
    fn spatial_resampling_matches_first_frame_padding_and_nearest_neighbors() {
        let mut source = Source::default();
        let mut weight = [0.0; 9];
        weight[8] = 1.0;
        source.insert("conv.weight", &[3, 3, 1, 1], &weight);
        source.insert("conv.bias", &[1], &[0.0]);
        let pool = ComputePool::new(2);

        let down = Conv::load(&source, "conv", 1, 1, Kernel::Downsample).unwrap();
        let values: Vec<_> = (1..=16).map(|value| value as f32).collect();
        let image = Map::from_planar(&values, 1, [4, 4]).unwrap();
        let result = down.forward(&pool, &image).unwrap();
        assert_eq!(result.shape, [2, 2]);
        assert_eq!(result.to_planar(1), [11.0, 0.0, 0.0, 0.0]);

        let up = Conv::load(&source, "conv", 1, 1, Kernel::Upsample).unwrap();
        let image = Map::from_planar(&[1.0, 2.0, 3.0, 4.0], 1, [2, 2]).unwrap();
        let result = up.forward(&pool, &image).unwrap();
        assert_eq!(result.shape, [4, 4]);
        assert_eq!(
            result.to_planar(1),
            [1.0, 2.0, 2.0, 0.0, 3.0, 4.0, 4.0, 0.0, 3.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0,]
        );
    }
}
