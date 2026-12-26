//! One submission per HiFT rate, keeping all 24 residual convolutions
//! on the device between the upsampler and the next rate.
use super::{check_cancel, Result, TensorSource, CHUNK, LOOKAHEAD, OVERLAP};
use crate::{
    compute::ComputePolicy,
    models::minicpmo::device::{vk, Device, Matrix, Post},
    vulkan::VulkanContext,
};

const LEN: usize = ((2 * (CHUNK + LOOKAHEAD) + OVERLAP) * 120 + 1) * 64;
const X: usize = 0;
const BASE: usize = LEN;
const Y: usize = 2 * LEN;
const TMP: usize = 3 * LEN;
const COLUMNS: usize = 4 * LEN;

struct Filter {
    alpha: usize,
    weight: Matrix,
    dilation: usize,
}

struct Block {
    taps: usize,
    filters: Vec<Filter>,
}

pub(super) struct Residuals {
    gpu: Device,
    kernel: usize,
    blocks: Vec<Block>,
}

impl Residuals {
    pub fn new(s: &dyn TensorSource, context: &'static VulkanContext) -> Result<Self> {
        let mut g = Device::new(
            s,
            context,
            COLUMNS + 11 * LEN,
            2 * 24 * (256 + 128 + 64),
            72,
        )?;
        let kernel = vk(g
            .ops
            .add_shader(include_bytes!("../../../../../shaders/bin/stream_hift.spv")))?;
        let mut blocks = Vec::with_capacity(12);
        for (i, source_kernel) in [7, 7, 11].into_iter().enumerate() {
            let channels = 256 >> i;
            for (j, taps) in [source_kernel, 3, 7, 11].into_iter().enumerate() {
                let name = if j == 0 {
                    format!("source_resblocks.{i}")
                } else {
                    format!("resblocks.{}", i * 3 + j - 1)
                };
                let mut filters = Vec::with_capacity(6);
                for (l, d) in [1, 3, 5].into_iter().enumerate() {
                    for (part, dilation) in [(1, d), (2, 1)] {
                        filters.push(Filter {
                            alpha: g.parameter(
                                s,
                                &format!("{name}.activations{part}.{l}.alpha"),
                                channels,
                            )?,
                            weight: g.filter(
                                s,
                                &format!("{name}.convs{part}.{l}"),
                                channels,
                                taps,
                            )?,
                            dilation,
                        });
                    }
                }
                blocks.push(Block { taps, filters });
            }
        }
        Ok(Self {
            gpu: g,
            kernel,
            blocks,
        })
    }

    pub fn stage(
        &self,
        stage: usize,
        x: &[f32],
        source: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let channels = 256 >> stage;
        let rows = x.len() / channels;
        if rows == 0 || rows * channels != x.len() || source.len() != x.len() || x.len() > LEN {
            return Err("Invalid MiniCPM-o HiFT device window".into());
        }
        let g = &self.gpu;
        g.write(X, x)?;
        g.write(BASE, source)?;
        let cmd = g.begin()?;
        let map = |op, dst, src, aux, k, d| {
            vk(g.ops.record_custom(
                &cmd,
                self.kernel,
                None,
                &[op, dst, src, rows, channels, aux, k, d].map(|v| v as u32),
                [(channels / 64) as u32, rows as u32, 1],
            ))
        };
        for (j, block) in self.blocks[stage * 4..stage * 4 + 4].iter().enumerate() {
            if j == 0 {
                map(0, Y, BASE, 0, 0, 0)?;
            } else {
                map(2, Y, BASE, 0, 0, 0)?;
            }
            for (l, f) in block.filters.iter().enumerate() {
                check_cancel(cancel)?;
                let (src, dst, post) = if l % 2 == 0 {
                    (Y, TMP, Post::Linear)
                } else {
                    (TMP, Y, Post::Residual(0))
                };
                map(3, COLUMNS, src, f.alpha, block.taps, f.dilation)?;
                g.linear(&cmd, &f.weight, COLUMNS, dst, rows, post)?;
            }
            if j == 0 {
                map(1, BASE, Y, X, 0, 0)?;
            } else {
                map(4, X, Y, j - 1, 0, 0)?;
            }
        }
        g.finish(cmd, "minicpmo_hift", rows, X, x.len())
    }
}

impl super::Vocoder {
    pub fn stage(
        &mut self,
        s: &dyn TensorSource,
        stage: usize,
        x: &[f32],
        source: &[f32],
        cancel: &dyn Fn() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        let policy = ComputePolicy::legacy();
        if policy == ComputePolicy::Cpu {
            return Ok(None);
        }
        if stage == 0 && self.device.is_none() {
            if let Some(context) = policy.context().map_err(|e| e.to_string())? {
                match Residuals::new(s, context) {
                    Ok(gpu) => self.device = Some(gpu),
                    Err(err) if policy == ComputePolicy::Auto => {
                        eprintln!("[GPU] MiniCPM-o uses host HiFT: {err}")
                    }
                    Err(err) => return Err(err),
                }
            }
        }
        let Some(gpu) = &self.device else {
            return Ok(None);
        };
        match gpu.stage(stage, x, source, cancel) {
            Ok(y) => Ok(Some(y)),
            Err(e) if policy == ComputePolicy::Auto && !cancel() => {
                self.device = None;
                eprintln!("[GPU] MiniCPM-o HiFT retrying on host: {e}");
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }
}
