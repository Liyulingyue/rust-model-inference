//! A chunk crosses the six low-rate layers and four high-rate layers
//! in one submission. Only the new keys, values and filter tails commit.
use super::{check_cancel, positions, Cache, Result, Speech, D, HEAD, LOOKAHEAD, MAX_FRAMES, MEL};
use crate::{
    models::minicpmo::device::{vk, Device, Matrix, Norm, Post},
    vulkan::VulkanContext,
};

// The reference has bidirectional attention, so encode it in one pass.
const ROWS: usize = super::MAX_PROMPT_FRAMES;
// The relative-attention shader keeps one score per key in shared memory.
const _: () = assert!(MAX_FRAMES <= 704);
const WINDOW: usize = MAX_FRAMES * D;
const POSITION: usize = (MAX_FRAMES + ROWS - 1) * D;
const X: usize = 0;
const N: usize = X + ROWS * D;
const Q: usize = N + ROWS * D;
const FF: usize = Q + ROWS * D;
const LEFT: usize = FF + 5 * ROWS * D;
const TAIL: usize = LEFT + 6 * D;
const KV: usize = TAIL + 6 * D;
const POS: usize = KV + 20 * WINDOW;
const PARAMS: usize = POS + 11 * POSITION;

struct Layer {
    norm: Norm,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    u: usize,
    bias: usize,
    out: Matrix,
    ff: Norm,
    up: Matrix,
    down: Matrix,
}

pub(super) struct Conformer {
    gpu: Device,
    relative: usize,
    taps: usize,
    embedding: [(Matrix, Norm); 2],
    conv: [Matrix; 3],
    layers: Vec<Layer>,
    norm: Norm,
    out: Matrix,
}

impl Conformer {
    pub fn new(context: &'static VulkanContext, model: &Speech) -> Result<Self> {
        let s = model.encoder.as_ref();
        let mut g = Device::new(s, context, PARAMS, (10 * 15 + 11) * D + MEL, 76)?;
        let relative = vk(g.ops.add_shader(include_bytes!(
            "../../../../../shaders/bin/stream_relative.spv"
        )))?;
        let taps = vk(g
            .ops
            .add_shader(include_bytes!("../../../../../shaders/bin/stream_taps.spv")))?;
        let mut embed = |prefix: &str| -> Result<_> {
            let weight = g.load(s, &format!("{prefix}embed.out.0"), D, D, true)?;
            let norm = g.load_norm(s, &format!("{prefix}embed.out.1"), D)?;
            // The conformer scales the complete normalized row by sqrt(D).
            for at in [norm.scale, norm.bias] {
                let values: Vec<_> = g
                    .read(at, D)?
                    .iter()
                    .map(|v| v * (D as f32).sqrt())
                    .collect();
                g.write(at, &values)?;
            }
            Ok((weight, norm))
        };
        let embedding = [embed("")?, embed("up_")?];
        let mut layers = Vec::with_capacity(10);
        let mut projections = Vec::with_capacity(10);
        for (prefix, count) in [("", 6), ("up_", 4)] {
            for i in 0..count {
                let p = format!("{prefix}encoders.{i}");
                let a = format!("{p}.self_attn");
                projections.push(g.load(s, &format!("{a}.linear_pos"), D, D, false)?);
                layers.push(Layer {
                    norm: g.load_norm(s, &format!("{p}.norm_mha"), D)?,
                    q: g.load(s, &format!("{a}.linear_q"), D, D, true)?,
                    k: g.load(s, &format!("{a}.linear_k"), D, D, true)?,
                    v: g.load(s, &format!("{a}.linear_v"), D, D, true)?,
                    u: g.load_param(s, &format!("{a}.pos_bias_u"), &[64, 8])?,
                    bias: g.load_param(s, &format!("{a}.pos_bias_v"), &[64, 8])?,
                    out: g.load(s, &format!("{a}.linear_out"), D, D, true)?,
                    ff: g.load_norm(s, &format!("{p}.norm_ff"), D)?,
                    up: g.load(s, &format!("{p}.feed_forward.w_1"), D, 4 * D, true)?,
                    down: g.load(s, &format!("{p}.feed_forward.w_2"), 4 * D, D, true)?,
                });
            }
        }
        // Relative positions are independent of the utterance. A window of
        // k keys starts at MAX_FRAMES-k in this shared sinusoidal table.
        g.write(POS, &positions(MAX_FRAMES)[..POSITION])?;
        let cmd = g.begin()?;
        for (i, m) in projections.iter().enumerate() {
            g.linear(
                &cmd,
                m,
                POS,
                POS + (i + 1) * POSITION,
                POSITION / D,
                Post::Linear,
            )?;
        }
        vk(cmd.submit_and_wait())?;
        Ok(Self {
            embedding,
            layers,
            taps,
            relative,
            conv: [
                g.filter(s, "pre_lookahead_layer.conv1", D, 4)?,
                g.filter(s, "pre_lookahead_layer.conv2", D, 3)?,
                g.filter(s, "up_layer.conv", D, 5)?,
            ],
            norm: g.load_norm(s, "after_norm", D)?,
            out: g.load(model.extra.as_ref(), "encoder_proj", D, MEL, true)?,
            gpu: g,
        })
    }

    pub fn run(
        &self,
        cache: &mut Cache,
        emb: &[f32],
        last: bool,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let g = &self.gpu;
        let codes = emb.len() / D;
        let low = codes
            .checked_sub(if last { 0 } else { LOOKAHEAD })
            .ok_or("Missing lookahead")?;
        if low == 0
            || low * 2 > ROWS
            || cache.conformer.len() != 10
            || cache.lookback.len() != 2 * D
            || cache.upsample.len() != 4 * D
        {
            return Err("Invalid MiniCPM-o conformer chunk".into());
        }
        g.write(N, emb)?;
        g.write(LEFT, &cache.lookback)?;
        g.write(LEFT + 2 * D, &cache.upsample)?;
        for (i, b) in cache.conformer.iter().enumerate() {
            let n = if i < 6 { low } else { low * 2 };
            if b.k.len() != b.v.len() || !b.k.len().is_multiple_of(D) || b.k.len() + n * D > WINDOW
            {
                return Err("Invalid MiniCPM-o conformer history".into());
            }
            g.write(KV + 2 * i * WINDOW, &b.k)?;
            g.write(KV + (2 * i + 1) * WINDOW, &b.v)?;
        }
        let cmd = g.begin()?;
        let pack = |src, left, tail, rows, taps, repeat| {
            vk(g.ops.record_custom(
                &cmd,
                self.taps,
                None,
                &[src, FF, left, tail, D, rows, 0, taps, repeat, codes, 0, 0].map(|v| v as u32),
                [(D / 64) as u32, rows as u32, 1],
            ))
        };
        let embed = |i: usize, rows| {
            let (m, norm) = &self.embedding[i];
            g.linear(&cmd, m, N, Q, rows, Post::Linear)?;
            g.norm(&cmd, norm, Q, X, rows, 1e-5)
        };
        embed(0, codes)?;
        pack(X, 0, 0, low, 4, 1)?;
        g.linear(&cmd, &self.conv[0], FF, N, low, Post::Leaky)?;
        pack(N, LEFT, TAIL, low, 3, 1)?;
        g.linear(&cmd, &self.conv[1], FF, X, low, Post::Residual(0))?;
        let mut rows = low;
        let mut updates = Vec::with_capacity(10);
        for (i, l) in self.layers.iter().enumerate() {
            check_cancel(cancel)?;
            if i == 6 {
                rows *= 2;
                pack(X, LEFT + 2 * D, TAIL + 2 * D, rows, 5, 2)?;
                g.linear(&cmd, &self.conv[2], FF, N, rows, Post::Linear)?;
                embed(1, rows)?;
            }
            let past = cache.conformer[i].k.len();
            let keys = past / D + rows;
            let k = KV + 2 * i * WINDOW;
            let v = k + WINDOW;
            let pos = POS + (i + 1) * POSITION + (MAX_FRAMES - keys) * D;
            g.norm(&cmd, &l.norm, X, N, rows, 1e-12)?;
            g.linear(&cmd, &l.q, N, Q, rows, Post::Linear)?;
            g.linear(&cmd, &l.k, N, k + past, rows, Post::Linear)?;
            g.linear(&cmd, &l.v, N, v + past, rows, Post::Linear)?;
            vk(g.ops.record_custom(
                &cmd,
                self.relative,
                None,
                &[Q, k, v, FF, pos, l.u, l.bias, keys].map(|n| n as u32),
                [rows as u32, (D / HEAD) as u32, 1],
            ))?;
            g.linear(&cmd, &l.out, FF, X, rows, Post::Residual(0))?;
            g.norm(&cmd, &l.ff, X, N, rows, 1e-12)?;
            g.linear(&cmd, &l.up, N, FF, rows, Post::Silu)?;
            g.linear(&cmd, &l.down, FF, X, rows, Post::Residual(0))?;
            updates.push((k + past, rows * D));
        }
        g.norm(&cmd, &self.norm, X, N, rows, 1e-5)?;
        g.linear(&cmd, &self.out, N, FF, rows, Post::Linear)?;
        let out = g.finish(cmd, "minicpmo_conformer", rows, FF, rows * MEL)?;
        let tails = g.read(TAIL, 6 * D)?;
        let delta = updates
            .into_iter()
            .map(|(k, n)| Ok((g.read(k, n)?, g.read(k + WINDOW, n)?)))
            .collect::<Result<Vec<_>>>()?;
        for (b, (k, v)) in cache.conformer.iter_mut().zip(delta) {
            b.append(k, v);
        }
        cache.lookback.copy_from_slice(&tails[..2 * D]);
        cache.upsample.copy_from_slice(&tails[2 * D..]);
        Ok(out)
    }
}
