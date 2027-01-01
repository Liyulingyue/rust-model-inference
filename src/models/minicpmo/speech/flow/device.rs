//! One submission per Euler evaluation. Both classifier-free guidance
//! branches share projections, but never share attention or convolution history.
use super::{
    check_cancel, conformer::Conformer, time_features, Block, Result, Source, Speech, D, DEPTH,
    HEAD, MAX_FRAMES, MAX_PROMPT_FRAMES, MEL, STEPS,
};
use crate::{
    compute::ComputePolicy,
    models::minicpmo::device::{vk, Device, Matrix, Norm, Post},
    vulkan::VulkanContext,
};
use std::sync::{Arc, Mutex, MutexGuard};

pub(super) fn acquire<'a>(
    workspace: &'a Mutex<Option<Estimator>>,
    model: &Speech,
) -> Result<Option<MutexGuard<'a, Option<Estimator>>>> {
    let Some(context) = ComputePolicy::legacy()
        .context()
        .map_err(|e| e.to_string())?
    else {
        return Ok(None);
    };
    let mut slot = workspace
        .lock()
        .map_err(|_| "MiniCPM-o GPU workspace poisoned")?;
    if let Some(gpu) = slot.as_ref() {
        if !Arc::ptr_eq(&model.flow, &gpu.source)
            || !Arc::ptr_eq(&model.encoder, &gpu.encoder_source)
            || !Arc::ptr_eq(&model.extra, &gpu.extra)
        {
            return Ok(None);
        }
    } else {
        match Estimator::new(context, model) {
            Ok(gpu) => *slot = Some(gpu),
            Err(e) => {
                eprintln!("[GPU] MiniCPM-o uses per-projection flow: {e}");
                return Ok(None);
            }
        }
    }
    Ok(Some(slot))
}

const ROWS: usize = 2 * MAX_PROMPT_FRAMES;
const X: usize = 0;
const N: usize = X + ROWS * D;
const Q: usize = N + ROWS * D;
const FF: usize = Q + ROWS * D;
const INPUT: usize = FF + ROWS * D * 4;
const MOD: usize = INPUT + ROWS * 320;
const MOD_WIDTH: usize = (9 * DEPTH + 2) * D;
const LEFT: usize = MOD + STEPS * MOD_WIDTH;
const TAIL: usize = LEFT + DEPTH * 8 * D;
const KV: usize = TAIL + DEPTH * 8 * D;
const WINDOW: usize = MAX_FRAMES * D;
const PARAMS: usize = KV + DEPTH * 4 * WINDOW;

struct Layer {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    out: Matrix,
    q_norm: Norm,
    k_norm: Norm,
    conv: [Matrix; 2],
    norm: Norm,
    up: Matrix,
    down: Matrix,
}

pub(super) struct Estimator {
    gpu: Device,
    source: Source,
    encoder_source: Source,
    extra: Source,
    pub(super) encoder: Conformer,
    taps: usize,
    time: [Matrix; 2],
    projection: Vec<Matrix>,
    cached: [Option<f32>; STEPS],
    input: Matrix,
    layers: Vec<Layer>,
    output: Matrix,
}

fn modulation(at: usize) -> Norm {
    Norm {
        scale: at + D,
        bias: at,
        width: D,
    }
}

impl Estimator {
    fn new(context: &'static VulkanContext, model: &Speech) -> Result<Self> {
        let source = &model.flow;
        let s = source.as_ref();
        vk(crate::vulkan::ops::require_online_attention(context))?;
        let mut g = Device::new(
            s,
            context,
            PARAMS,
            DEPTH * (13 * D + 4 * HEAD) + 3 * D + MEL + MOD_WIDTH,
            DEPTH * 9 + 5,
        )?;
        let time = [
            g.load(s, "estimator.t_embedder.mlp.0", 256, D, true)?,
            g.load(s, "estimator.t_embedder.mlp.2", D, D, true)?,
        ];
        let mut projection = Vec::with_capacity(DEPTH + 1);
        let taps = vk(g
            .ops
            .add_shader(include_bytes!("../../../../../shaders/bin/stream_taps.spv")))?;
        let mut layers = Vec::with_capacity(DEPTH);
        for i in 0..DEPTH {
            let p = format!("estimator.blocks.{i}");
            projection.push(g.load(s, &format!("{p}.adaLN_modulation.1"), D, 9 * D, true)?);
            layers.push(Layer {
                q: g.load(s, &format!("{p}.attn.to_q"), D, D, true)?,
                k: g.load(s, &format!("{p}.attn.to_k"), D, D, true)?,
                v: g.load(s, &format!("{p}.attn.to_v"), D, D, true)?,
                out: g.load(s, &format!("{p}.attn.proj"), D, D, true)?,
                q_norm: g.load_norm(s, &format!("{p}.attn.q_norm"), HEAD)?,
                k_norm: g.load_norm(s, &format!("{p}.attn.k_norm"), HEAD)?,
                conv: [
                    g.filter(s, &format!("{p}.conv.block.1"), D, 3)?,
                    g.filter(s, &format!("{p}.conv.block.6"), D, 3)?,
                ],
                norm: g.load_norm(s, &format!("{p}.conv.block.3"), D)?,
                up: g.load(s, &format!("{p}.mlp.fc1"), D, 2048, true)?,
                down: g.load(s, &format!("{p}.mlp.fc2"), 2048, D, true)?,
            });
        }
        projection.push(g.load(
            s,
            "estimator.final_layer.adaLN_modulation.1",
            D,
            2 * D,
            true,
        )?);
        Ok(Self {
            source: source.clone(),
            taps,
            layers,
            time,
            projection,
            cached: [None; STEPS],
            encoder_source: model.encoder.clone(),
            extra: model.extra.clone(),
            encoder: Conformer::new(context, model)?,
            input: g.load(s, "estimator.in_proj", 320, D, true)?,
            output: g.load(s, "estimator.final_layer.linear", D, MEL, true)?,
            gpu: g,
        })
    }

    pub fn accepts(&self, x: &[f32], blocks: &[Block]) -> bool {
        let rows = x.len() / (2 * 320);
        (2..=ROWS / 2).contains(&rows)
            && x.len() == rows * 2 * 320
            && blocks.len() == DEPTH * 2
            && blocks.iter().all(|b| {
                b.kv.k.len() == b.kv.v.len()
                    && b.kv.k.len().is_multiple_of(D)
                    && b.kv.k.len() + rows * D <= WINDOW
                    && b.left.iter().all(|tail| tail.len() == 2 * D)
            })
    }

    pub fn run(
        &mut self,
        x: &[f32],
        blocks: &mut [Block],
        step: usize,
        time: f32,
        cancel: &dyn Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let g = &self.gpu;
        let rows = x.len() / 320;
        let n = rows / 2;
        g.write(INPUT, x)?;
        let base = MOD + step * MOD_WIDTH;
        let prepare = self.cached[step] != Some(time);
        if prepare {
            g.write(N, &time_features(time))?;
        }
        // Leave the first n rows of each KV window for the prepended rows.
        for (i, b) in blocks.iter().enumerate() {
            let k = KV + 2 * i * WINDOW + n * D;
            g.write(k, &b.kv.k)?;
            g.write(k + WINDOW, &b.kv.v)?;
            for (j, left) in b.left.iter().enumerate() {
                g.write(LEFT + ((i / 2) * 4 + j * 2 + i % 2) * 2 * D, left)?;
            }
        }
        let cmd = g.begin()?;
        // Each Euler step uses the same time embedding in every speech chunk.
        if prepare {
            g.linear(&cmd, &self.time[0], N, Q, 1, Post::Silu)?;
            g.linear(&cmd, &self.time[1], Q, N, 1, Post::Silu)?;
            for (i, m) in self.projection.iter().enumerate() {
                g.linear(&cmd, m, N, base + i * 9 * D, 1, Post::AdaLn)?;
            }
        }
        g.linear(&cmd, &self.input, INPUT, X, rows, Post::Linear)?;
        for (i, layer) in self.layers.iter().enumerate() {
            check_cancel(cancel)?;
            let a = base + i * 9 * D;
            g.norm(&cmd, &modulation(a), X, N, rows, 1e-6)?;
            g.linear(&cmd, &layer.q, N, Q, rows, Post::Linear)?;
            g.norm(&cmd, &layer.q_norm, Q, Q, rows * 8, 1e-5)?;
            for branch in 0..2 {
                let idx = 2 * i + branch;
                let k = KV + 2 * idx * WINDOW;
                let v = k + WINDOW;
                let y = branch * n * D;
                g.linear(&cmd, &layer.k, N + y, k, n, Post::Linear)?;
                g.norm(&cmd, &layer.k_norm, k, k, n * 8, 1e-5)?;
                g.linear(&cmd, &layer.v, N + y, v, n, Post::Linear)?;
                g.attend(
                    &cmd,
                    [Q + y, k, v, FF + y],
                    [D, HEAD],
                    n,
                    n + blocks[idx].kv.k.len() / D,
                )?;
            }
            g.linear(&cmd, &layer.out, FF, X, rows, Post::Residual(a + 2 * D))?;
            g.norm(&cmd, &modulation(a + 6 * D), X, N, rows, 1e-6)?;
            for (j, conv) in layer.conv.iter().enumerate() {
                let history = (2 * i + j) * 4 * D;
                vk(g.ops.record_custom(
                    &cmd,
                    self.taps,
                    None,
                    &[
                        N,
                        FF,
                        LEFT + history,
                        TAIL + history,
                        D,
                        n,
                        j,
                        3,
                        1,
                        n,
                        0,
                        0,
                    ]
                    .map(|v| v as u32),
                    [(D / 64) as u32, n as u32, 2],
                ))?;
                if j == 0 {
                    g.linear(&cmd, conv, FF, N, rows, Post::Linear)?;
                    g.norm(&cmd, &layer.norm, N, N, rows, 1e-5)?;
                } else {
                    g.linear(&cmd, conv, FF, X, rows, Post::Residual(a + 8 * D))?;
                }
            }
            g.norm(&cmd, &modulation(a + 3 * D), X, N, rows, 1e-6)?;
            g.linear(&cmd, &layer.up, N, FF, rows, Post::Gelu)?;
            g.linear(&cmd, &layer.down, FF, X, rows, Post::Residual(a + 5 * D))?;
        }
        g.norm(&cmd, &modulation(base + DEPTH * 9 * D), X, N, rows, 1e-6)?;
        g.linear(&cmd, &self.output, N, FF, rows, Post::Linear)?;
        let out = g.finish(cmd, "minicpmo_dit", rows, FF, rows * MEL)?;
        self.cached[step] = Some(time);
        let tails = g.read(TAIL, DEPTH * 8 * D)?;
        let mut delta = Vec::with_capacity(DEPTH * 2);
        for i in 0..DEPTH * 2 {
            let k = KV + 2 * i * WINDOW;
            delta.push((g.read(k, n * D)?, g.read(k + WINDOW, n * D)?));
        }
        for (i, (b, (k, v))) in blocks.iter_mut().zip(delta).enumerate() {
            b.kv.prepend(k, v);
            for (j, left) in b.left.iter_mut().enumerate() {
                let t = ((i / 2) * 4 + j * 2 + i % 2) * 2 * D;
                left.copy_from_slice(&tails[t..t + 2 * D]);
            }
        }
        Ok(out)
    }
}
