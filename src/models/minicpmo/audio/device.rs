//! The microphone's attention window lasts at most 30 seconds. Append
//! keys and values in place, while retaining the host copy for Auto.
use super::super::device::{region, vk, Device, Matrix, Norm, Post};
use super::{AudioKv, CHUNK, DIM, MELS, WIDTH};
use crate::{core::tensor::TensorSource, vulkan::VulkanContext};

const WORK: usize = 3 * DIM + 2 * WIDTH;
const WINDOW: usize = 1500 * DIM;

struct Layer {
    attention: Norm,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    mlp: Norm,
    up: Matrix,
    down: Matrix,
    bias: usize,
}

pub(super) struct Whisper {
    gpu: Device,
    gelu: usize,
    taps: usize,
    conv: [(Matrix, usize); 2],
    position: usize,
    layers: Vec<Layer>,
    norm: Norm,
    first: Matrix,
    second: Matrix,
}

impl Whisper {
    pub fn new(context: &'static VulkanContext, s: &dyn TensorSource) -> Result<Self, String> {
        Self::load(context, s, CHUNK * WORK + 24 * 2 * WINDOW)
    }

    // An offline clip needs the KV of only the current layer.
    pub fn clip(
        context: &'static VulkanContext,
        s: &dyn TensorSource,
        mel: &[f32],
    ) -> Result<Vec<f32>, String> {
        let rows = (mel.len() / MELS).div_ceil(2);
        let gpu = Self::load(context, s, rows * WORK + 2 * WINDOW)?;
        gpu.forward(mel, 0, None, &|| false)
    }

    fn load(
        context: &'static VulkanContext,
        s: &dyn TensorSource,
        scratch: usize,
    ) -> Result<Self, String> {
        vk(crate::vulkan::ops::require_online_attention(context))?;
        let mut gpu = Device::new(
            s,
            context,
            scratch,
            24 * 12 * DIM + 4 * DIM + 2 * WIDTH + WINDOW,
            24 * 6 + 4,
        )?;
        let gelu = vk(gpu
            .ops
            .add_shader(include_bytes!("../../../../shaders/bin/bias_gelu.spv")))?;
        let mut layers = Vec::with_capacity(24);
        for i in 0..24 {
            let p = format!("encoder.blocks.{i}");
            // The existing erf-GELU kernel includes the bias.
            let mut up = gpu.load(s, &format!("{p}.mlp.0"), DIM, WIDTH, true)?;
            let bias = std::mem::take(&mut up.bias);
            layers.push(Layer {
                attention: gpu.load_norm(s, &format!("{p}.attn_ln"), DIM)?,
                q: gpu.load(s, &format!("{p}.attn.query"), DIM, DIM, true)?,
                k: gpu.load(s, &format!("{p}.attn.key"), DIM, DIM, false)?,
                v: gpu.load(s, &format!("{p}.attn.value"), DIM, DIM, true)?,
                out: gpu.load(s, &format!("{p}.attn.out"), DIM, DIM, true)?,
                mlp: gpu.load_norm(s, &format!("{p}.mlp_ln"), DIM)?,
                up,
                bias,
                down: gpu.load(s, &format!("{p}.mlp.2"), WIDTH, DIM, true)?,
            });
        }
        Ok(Self {
            gelu,
            layers,
            taps: vk(gpu
                .ops
                .add_shader(include_bytes!("../../../../shaders/bin/stream_taps.spv")))?,
            conv: [
                gpu.whisper_filter(s, "encoder.conv1", MELS, DIM)?,
                gpu.whisper_filter(s, "encoder.conv2", DIM, DIM)?,
            ],
            position: gpu.load_param(s, "encoder.positional_embedding", &[DIM as u64, 1500])?,
            norm: gpu.load_norm(s, "encoder.ln_post", DIM)?,
            first: gpu.load(s, "audio_projector.linear1", DIM, WIDTH, true)?,
            second: gpu.load(s, "audio_projector.linear2", WIDTH, WIDTH, true)?,
            gpu,
        })
    }

    pub fn forward(
        &self,
        mel: &[f32],
        past: usize,
        cache: Option<&mut [AudioKv; 24]>,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>, String> {
        let frames = mel.len() / MELS;
        let streaming = cache.is_some();
        let count = if streaming { CHUNK } else { frames.div_ceil(2) };
        if count == 0
            || past + count > 1500
            || mel.len() != frames * MELS
            || (streaming && !matches!(frames, 102 | 104))
        {
            return Err("Invalid MiniCPM-o audio window".into());
        }
        let x = 0;
        let norm = count * DIM;
        let q = norm * 2;
        let ff = norm * 3;
        let out = ff + count * WIDTH;
        let cache_at = out + count * WIDTH;
        let stride = if streaming { 2 * WINDOW } else { 0 };
        let g = &self.gpu;
        g.write(x, mel)?;
        let cmd = g.begin()?;
        let activate = |src, bias, width: usize, rows| {
            vk(g.ops.record_custom(
                &cmd,
                self.gelu,
                None,
                &[src as u32, bias as u32, width as u32],
                [(width / 64) as u32, 1, rows as u32],
            ))
        };
        for (i, (filter, bias)) in self.conv.iter().enumerate() {
            let (src, dst, width, rows, skip) = if i == 0 {
                (x, out, MELS, frames, 0)
            } else {
                (out, x, DIM, count, usize::from(streaming && frames == 104))
            };
            vk(g.ops.record_custom(
                &cmd,
                self.taps,
                None,
                &[src, ff, 0, 0, width, rows, 0, 3, 1, frames, i + 1, skip].map(|v| v as u32),
                [width.div_ceil(64) as u32, rows as u32, 1],
            ))?;
            g.linear(&cmd, filter, ff, dst, rows, Post::Linear)?;
            activate(dst, *bias, DIM, rows)?;
        }
        vk(g.ops.record_add(
            &cmd,
            region(x, count * DIM),
            region(self.position + past * DIM, count * DIM),
            count * DIM,
        ))?;
        for (i, layer) in self.layers.iter().enumerate() {
            if cancel() {
                return Err("audio streaming cancelled".into());
            }
            let k = cache_at + i * stride;
            let v = k + WINDOW;
            g.norm(&cmd, &layer.attention, x, norm, count, 1e-5)?;
            g.linear(&cmd, &layer.q, norm, q, count, Post::Linear)?;
            g.linear(&cmd, &layer.k, norm, k + past * DIM, count, Post::Linear)?;
            g.linear(&cmd, &layer.v, norm, v + past * DIM, count, Post::Linear)?;
            // A query attends the entire current second and preceding seconds.
            for start in (0..count).step_by(CHUNK) {
                let size = CHUNK.min(count - start);
                let offset = start * DIM;
                g.attend(
                    &cmd,
                    [q + offset, k, v, norm + offset],
                    [DIM, 64],
                    size,
                    past + start + size,
                )?;
            }
            g.linear(&cmd, &layer.out, norm, x, count, Post::Residual(0))?;
            g.norm(&cmd, &layer.mlp, x, norm, count, 1e-5)?;
            g.linear(&cmd, &layer.up, norm, ff, count, Post::Linear)?;
            activate(ff, layer.bias, WIDTH, count)?;
            g.linear(&cmd, &layer.down, ff, x, count, Post::Residual(0))?;
        }
        g.norm(&cmd, &self.norm, x, norm, count, 1e-5)?;
        g.linear(&cmd, &self.first, norm, ff, count, Post::Relu)?;
        g.linear(&cmd, &self.second, ff, out, count, Post::Linear)?;
        let scope = if streaming {
            "minicpmo_microphone"
        } else {
            "minicpmo_clip"
        };
        let projected = g.finish(cmd, scope, count, out, count * WIDTH)?;
        let Some(cache) = cache else {
            return Ok(super::pool_rows(&projected));
        };
        // Read all deltas before committing any host state.
        let mut delta = Vec::with_capacity(24);
        for i in 0..24 {
            let k = cache_at + i * stride + past * DIM;
            delta.push((g.read(k, count * DIM)?, g.read(k + WINDOW, count * DIM)?));
        }
        for (layer, (k, v)) in cache.iter_mut().zip(delta) {
            layer.keys.extend_from_slice(k);
            layer.values.extend_from_slice(v);
        }
        Ok(super::pool_rows(&projected))
    }
}
