use super::dit::Conv;
use super::{trace, CHANNELS};
use crate::core::{tensor::TensorSource, thread_pool::ComputePool};
use image::RgbImage;

struct MemoryBlock<'a> {
    layers: [Conv<'a>; 3],
    previous: Option<Vec<f32>>,
}

impl<'a> MemoryBlock<'a> {
    fn load(source: &'a dyn TensorSource, index: usize, dim: usize) -> Result<Self, String> {
        let prefix = format!("iris.tae.decoder.{index}.conv");
        Ok(Self {
            layers: [
                Conv::load(source, format!("{prefix}.0"), [dim, 2 * dim, 3, 3], true)?,
                Conv::load(source, format!("{prefix}.2"), [dim, dim, 3, 3], true)?,
                Conv::load(source, format!("{prefix}.4"), [dim, dim, 3, 3], true)?,
            ],
            previous: None,
        })
    }

    fn run(
        &mut self,
        pool: &ComputePool,
        frame: Vec<f32>,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, String> {
        let mut input = Vec::with_capacity(frame.len() * 2);
        input.extend(&frame);
        if let Some(previous) = self.previous.replace(frame) {
            input.extend(previous);
        } else {
            input.resize(input.len() * 2, 0.);
        }
        for (index, layer) in self.layers.iter().enumerate() {
            input = layer.run(pool, &input, height, width)?;
            if index != 2 {
                input.iter_mut().for_each(|x| *x = x.max(0.));
            }
        }
        let previous = self.previous.as_ref().unwrap();
        input
            .iter_mut()
            .zip(previous)
            .for_each(|(x, y)| *x = (*x + y).max(0.));
        Ok(input)
    }
}

struct Stage<'a> {
    blocks: [MemoryBlock<'a>; 3],
    grow: Conv<'a>,
    output: Conv<'a>,
    stride: usize,
}

impl<'a> Stage<'a> {
    fn load(
        source: &'a dyn TensorSource,
        index: usize,
        input: usize,
        output: usize,
        stride: usize,
    ) -> Result<Self, String> {
        Ok(Self {
            blocks: [
                MemoryBlock::load(source, index, input)?,
                MemoryBlock::load(source, index + 1, input)?,
                MemoryBlock::load(source, index + 2, input)?,
            ],
            grow: Conv::load(
                source,
                format!("iris.tae.decoder.{}.conv", index + 4),
                [input * stride, input, 1, 1],
                false,
            )?,
            output: Conv::load(
                source,
                format!("iris.tae.decoder.{}", index + 5),
                [output, input, 3, 3],
                false,
            )?,
            stride,
        })
    }
}

pub(super) struct Decoder<'a> {
    input: Conv<'a>,
    stages: [Stage<'a>; 3],
    output: Conv<'a>,
    startup_frames: usize,
}

impl<'a> Decoder<'a> {
    pub fn load(source: &'a dyn TensorSource) -> Result<Self, String> {
        Ok(Self {
            input: Conv::load(
                source,
                "iris.tae.decoder.1".into(),
                [256, CHANNELS, 3, 3],
                true,
            )?,
            stages: [
                Stage::load(source, 3, 256, 128, 1)?,
                Stage::load(source, 9, 128, 64, 2)?,
                Stage::load(source, 15, 64, 64, 2)?,
            ],
            output: Conv::load(source, "iris.tae.decoder.22".into(), [12, 64, 3, 3], true)?,
            startup_frames: 3,
        })
    }

    pub fn decode(
        &mut self,
        pool: &ComputePool,
        latents: &[f32],
        height: usize,
        width: usize,
        mut emit: impl FnMut(RgbImage) -> Result<(), String>,
    ) -> Result<(), String> {
        for latent in latents.chunks_exact(CHANNELS * height * width) {
            let clamped = latent
                .iter()
                .map(|x| (x / 3.).tanh() * 3.)
                .collect::<Vec<_>>();
            let mut features = self.input.run(pool, &clamped, height, width)?;
            features.iter_mut().for_each(|x| *x = x.max(0.));
            let mut batch = vec![features];
            let (mut h, mut w) = (height, width);
            for stage in &mut self.stages {
                let mut next = Vec::new();
                for mut x in batch {
                    for block in &mut stage.blocks {
                        x = block.run(pool, x, h, w)?;
                    }
                    let x = stage.grow.run(pool, &x, h, w)?;
                    let frame_size = x.len() / stage.stride;
                    for frame in x.chunks_exact(frame_size) {
                        let frame = upsample(frame, h, w);
                        next.push(stage.output.run(pool, &frame, h * 2, w * 2)?);
                    }
                }
                batch = next;
                h *= 2;
                w *= 2;
            }
            for mut frame in batch {
                if self.startup_frames != 0 {
                    self.startup_frames -= 1;
                    continue;
                }
                frame.iter_mut().for_each(|x| *x = x.max(0.));
                let frame = self.output.run(pool, &frame, h, w)?;
                let plane = h * w;
                let mut rgb = vec![0.; 3 * h * 2 * w * 2];
                for y in 0..h * 2 {
                    for x in 0..w * 2 {
                        let index = (y / 2) * w + x / 2;
                        for c in 0..3 {
                            let channel = c * 4 + (y % 2) * 2 + x % 2;
                            rgb[(y * w * 2 + x) * 3 + c] =
                                frame[channel * plane + index].clamp(0., 1.);
                        }
                    }
                }
                trace("iris.rgb", &[h * 2, w * 2, 3], &rgb);
                let bytes = rgb.into_iter().map(|x| (x * 255.) as u8).collect();
                let frame = RgbImage::from_raw((w * 2) as u32, (h * 2) as u32, bytes)
                    .ok_or("Invalid Iris decoded frame shape")?;
                emit(frame)?;
            }
        }
        Ok(())
    }
}

fn upsample(input: &[f32], height: usize, width: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(input.len() * 4);
    for channel in input.chunks_exact(height * width) {
        for row in channel.chunks_exact(width) {
            for _ in 0..2 {
                result.extend(row.iter().flat_map(|&x| [x, x]));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_upsample_duplicates_axes_without_mixing_channels() {
        assert_eq!(
            upsample(&[1., 2., 3., 4.], 1, 2),
            [1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4., 3., 3., 4., 4.]
        );
    }
}
