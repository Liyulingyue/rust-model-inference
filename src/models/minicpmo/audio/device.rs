//! Whisper and S3 share the projections and feed-forward blocks.
//! Whisper retains the microphone's 30-second KV window on the host for Auto.
use super::super::device::{region, vk, Device, Matrix, Norm, Post};
use super::{AudioKv, CHUNK, DIM, MELS, WIDTH};
use crate::{
    core::tensor::TensorSource,
    vulkan::{ops::TokenCommands, VulkanContext},
};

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

// Both encoders keep the residual stream at offset zero.
impl Layer {
    fn load(g: &mut Device, s: &dyn TensorSource, p: &str, dim: usize) -> Result<Self, String> {
        // The existing erf-GELU kernel includes the bias.
        let mut up = g.load(s, &format!("{p}.mlp.0"), dim, 4 * dim, true)?;
        let bias = std::mem::take(&mut up.bias);
        Ok(Self {
            attention: g.load_norm(s, &format!("{p}.attn_ln"), dim)?,
            q: g.load(s, &format!("{p}.attn.query"), dim, dim, true)?,
            k: g.load(s, &format!("{p}.attn.key"), dim, dim, false)?,
            v: g.load(s, &format!("{p}.attn.value"), dim, dim, true)?,
            out: g.load(s, &format!("{p}.attn.out"), dim, dim, true)?,
            mlp: g.load_norm(s, &format!("{p}.mlp_ln"), dim)?,
            up,
            bias,
            down: g.load(s, &format!("{p}.mlp.2"), 4 * dim, dim, true)?,
        })
    }

    fn projections(
        &self,
        g: &Device,
        cmd: &TokenCommands<'_>,
        [norm, q, k, v]: [usize; 4],
        rows: usize,
    ) -> Result<(), String> {
        g.norm(cmd, &self.attention, 0, norm, rows, 1e-5)?;
        for (m, dst) in [(&self.q, q), (&self.k, k), (&self.v, v)] {
            g.linear(cmd, m, norm, dst, rows, Post::Linear)?;
        }
        Ok(())
    }

    fn feed_forward(
        &self,
        g: &Device,
        cmd: &TokenCommands<'_>,
        gelu: usize,
        norm: usize,
        ff: usize,
        rows: usize,
    ) -> Result<(), String> {
        g.norm(cmd, &self.mlp, 0, norm, rows, 1e-5)?;
        g.linear(cmd, &self.up, norm, ff, rows, Post::Linear)?;
        activate(g, cmd, gelu, ff, self.bias, 4 * self.mlp.width, rows)?;
        g.linear(cmd, &self.down, ff, 0, rows, Post::Residual(0))
    }
}

fn activate(
    g: &Device,
    cmd: &TokenCommands<'_>,
    kernel: usize,
    src: usize,
    bias: usize,
    width: usize,
    rows: usize,
) -> Result<(), String> {
    vk(g.ops.record_custom(
        cmd,
        kernel,
        None,
        &[src as u32, bias as u32, width as u32],
        [(width / 64) as u32, 1, rows as u32],
    ))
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
            layers.push(Layer::load(&mut gpu, s, &p, DIM)?);
        }
        Ok(Self {
            gelu,
            layers,
            taps: vk(gpu
                .ops
                .add_shader(include_bytes!("../../../../shaders/bin/stream_taps.spv")))?,
            conv: [
                gpu.audio_filter(s, "encoder.conv1", MELS, DIM, true)?,
                gpu.audio_filter(s, "encoder.conv2", DIM, DIM, true)?,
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
            activate(g, &cmd, self.gelu, dst, *bias, DIM, rows)?;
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
            let past_at = past * DIM;
            layer.projections(g, &cmd, [norm, q, k + past_at, v + past_at], count)?;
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
            layer.feed_forward(g, &cmd, self.gelu, norm, ff, count)?;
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
            return Ok(super::pool_rows(&projected, WIDTH));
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
        Ok(super::pool_rows(&projected, WIDTH))
    }
}

// S3 shares Whisper's block layout. It rotates Q and K, attends to the whole
// reference and adds a centered depthwise filter of V to the output.
pub fn s3(
    context: &'static VulkanContext,
    s: &dyn TensorSource,
    mel: &[f32],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<f32>, String> {
    use super::{S3_BINS as BINS, S3_DIM as D};
    vk(crate::vulkan::ops::require_online_attention(context))?;
    let frames = mel.len() / BINS;
    if frames == 0 || frames > 1000 || frames * BINS != mel.len() {
        return Err("Invalid S3 reference window".into());
    }
    let rows = frames.div_ceil(4);
    let n = D * rows;
    let (q, k, v, rope) = (2 * n, 3 * n, 4 * n, 6 * n);
    let mut g = Device::new(
        s,
        context,
        rope + rows * 64,
        6 * (12 + 31) * D + 2 * D + 8,
        6 * 6 + 3,
    )?;
    let taps = vk(g
        .ops
        .add_shader(include_bytes!("../../../../shaders/bin/stream_taps.spv")))?;
    let gelu = vk(g
        .ops
        .add_shader(include_bytes!("../../../../shaders/bin/bias_gelu.spv")))?;
    let conv = [
        g.audio_filter(s, "s3.conv1", BINS, D, false)?,
        g.audio_filter(s, "s3.conv2", D, D, false)?,
    ];
    let mut layers = Vec::with_capacity(6);
    for i in 0..6 {
        let p = format!("s3.blocks.{i}");
        layers.push((
            Layer::load(&mut g, s, &p, D)?,
            g.load_param(
                s,
                &format!("{p}.attn.fsmn_block.weight"),
                &[31, 1, D as u64],
            )?,
        ));
    }
    let digits = g.load(s, "s3.quantizer.project_in", D, 8, true)?;
    let mut rotations = vec![0.; rows * 64];
    for (i, row) in rotations.chunks_exact_mut(64).enumerate() {
        crate::vulkan::ops::fill_rope_neox(row, i, 10000.);
    }
    g.write(rope, &rotations)?;
    g.write(0, mel)?;
    let cmd = g.begin()?;
    // The first convolution fits in the first two windows. Both convolutions
    // and the feed-forward expansion reuse the four windows starting at Q.
    let mut available = frames;
    for ((filter, bias), width) in conv.iter().zip([BINS, D]) {
        let count = available.div_ceil(2);
        vk(g.ops.record_custom(
            &cmd,
            taps,
            None,
            &[0, q, 0, 0, width, count, 0, 3, 1, available, 2, 0].map(|v| v as u32),
            [(width / 64) as u32, count as u32, 1],
        ))?;
        g.linear(&cmd, filter, q, 0, count, Post::Linear)?;
        activate(&g, &cmd, gelu, 0, *bias, D, count)?;
        available = count;
    }
    for (layer, filter) in &layers {
        if cancel() {
            return Err("S3 encoding cancelled".into());
        }
        layer.projections(&g, &cmd, [n, q, k, v], rows)?;
        vk(g.ops.record_rope_neox_rows(
            &cmd,
            region(q, n),
            region(k, n),
            20,
            20,
            64,
            region(rope, rows * 64),
            rows,
        ))?;
        g.attend(&cmd, [q, k, v, n], [D, 64], rows, rows)?;
        g.linear(&cmd, &layer.out, n, q, rows, Post::Linear)?;
        vk(g.ops.record_custom(
            &cmd,
            taps,
            None,
            &[v, q, *filter, 0, D, rows, 0, 31, 1, rows, 1, 0].map(|v| v as u32),
            [(D / 64) as u32, rows as u32, 1],
        ))?;
        vk(g.ops.record_add(&cmd, region(0, n), region(q, n), n))?;
        layer.feed_forward(&g, &cmd, gelu, n, q, rows)?;
    }
    g.linear(&cmd, &digits, 0, n, rows, Post::Linear)?;
    g.finish(cmd, "minicpmo_s3", rows, n, rows * 8)
}
