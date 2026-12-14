//! Vulkan execution of the world/action transformer. The model owns one
//! shape-specific arena and its immutable projection cache. Only input,
//! output and explicitly requested parity checkpoints cross the host boundary.
mod layout;
mod record;
mod schedule;

use super::super::{check_state, initial_state, prediction, Grid, Prediction};
use super::{
    AttentionSpec, Block, Config, Dit, Feature, Input, Matrix, Precision, Rope, Update, Weights,
    ACTION, EPS, TEXT, VIDEO,
};
use crate::core::thread_pool::ComputePool;
use crate::vulkan::ops::{linear_graph::LinearGraph, ArenaRegion as Region, TokenCommands};
use crate::vulkan::{VulkanContext, VulkanError};
use layout::{Inventory, Layout, Memory, Shape};
use record::{Counts, Recording};
use schedule::{Cost, Stage};
use std::collections::HashMap;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, VulkanError>;

pub(crate) struct Workspace {
    layout: Layout,
    constants: HashMap<usize, Region>,
    graph: LinearGraph,
    bf16: bool,
    rms: usize,
    point: usize,
    euler: usize,
    memory: Memory,
    limit: u64,
    keep_all: bool,
    counts: Counts,
    profile: Option<Profile>,
    stages: Vec<(Stage, Cost)>,
}

#[derive(Default)]
struct Profile {
    bind: Duration,
    submit_wait: Duration,
    start_reused: usize,
}

impl Workspace {
    pub fn matches(&self, cfg: &Config, input: &Input, text_rows: usize) -> bool {
        self.layout.shape == Shape::new(cfg, input, text_rows)
    }

    pub fn new(
        context: &'static VulkanContext,
        dit: &Dit<'_>,
        w: &Weights<'_>,
        input: &Input,
        text_rows: usize,
    ) -> Result<Option<Self>> {
        let limit = match std::env::var("RMI_MOTUBRAIN_CACHE_MIB") {
            Ok(s) => s
                .parse::<u64>()
                .ok()
                .and_then(|n| n.checked_mul(1 << 20))
                .ok_or_else(|| {
                    VulkanError::InitFailed(
                        "RMI_MOTUBRAIN_CACHE_MIB expects a non-negative MiB count".into(),
                    )
                })?,
            Err(_) => u64::MAX,
        };
        let Some(inv) = Inventory::new(w) else {
            return Ok(None);
        };
        let shape = Shape::new(dit.cfg, input, text_rows);
        let available = context
            .available_device_bytes(0)
            .saturating_sub(inv.memory.peak_stage)
            .min(context.max_storage_buffer_range() as u64);
        let Some(layout) = Layout::plan(dit.cfg, shape, inv.constants.len(), available as usize)
        else {
            return Ok(None);
        };
        let mut graph = LinearGraph::new(context, layout.size, inv.count, inv.max_in, inv.max_out)?;
        let bf16 = matches!(dit.precision, Precision::Bf16);
        if bf16 && dit.cfg.head_width() <= 128 {
            graph.enable_sequential_online_sum()?;
        }
        let rms = graph.add_shader(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/bin/motubrain_rms.spv"
        )))?;
        let point = graph.add_shader(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/bin/motubrain_pointwise.spv"
        )))?;
        let euler = graph.add_shader(include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/shaders/bin/motubrain_euler.spv"
        )))?;
        graph.ops().write_f32(layout.constants, &inv.constants)?;
        let available = context.available_device_bytes(0);
        let budget = inv.memory.budget(available, limit);
        graph.set_budget(budget)?;
        let keep_all = budget >= inv.memory.total;
        if tracing() {
            eprintln!("motubrain2 graph available_bytes={available} arena_bytes={} weight_bytes={} peak_stage_bytes={} cache_budget={} full={} tile={} cache_modulation={} cache_geometry={}",
                layout.size, inv.memory.total, inv.memory.peak_stage, budget, keep_all, layout.tile,
                layout.cache_mod, layout.cache_features);
        }
        Ok(Some(Self {
            layout,
            constants: inv.offsets,
            graph,
            bf16,
            rms,
            point,
            euler,
            memory: inv.memory,
            limit,
            keep_all,
            counts: Counts::default(),
            profile: None,
            stages: schedule::stages(w.blocks.len()),
        }))
    }

    fn begin_request(
        &mut self,
        dit: &Dit<'_>,
        w: &Weights<'_>,
        input: &Input,
        video_levels: &[f32],
        action_levels: &[f32],
    ) -> Result<()> {
        let l = &self.layout;
        let mut values = vec![0.0; l.conditioning.size / 4];
        let mut set = |region: Region, src: &[f32]| {
            let start = (region.offset - l.conditioning.offset) / 4;
            values[start..start + region.size / 4].copy_from_slice(src);
        };
        // Video and text share their clock. Store the two clocks as two
        // contiguous batches so an entire Euler schedule is one projection.
        let mut times = vec![0.0; l.times.size / 4];
        let dim = dit.cfg.time_dim;
        for i in 0..l.shape.steps {
            let x = dit.time_features([video_levels[i], action_levels[i]]);
            for j in 0..2 {
                let offset = (j * l.shape.steps + i) * dim;
                times[offset..offset + dim].copy_from_slice(&x[j * dim..(j + 1) * dim]);
            }
        }
        set(l.times, &times);
        set(
            l.text,
            if input.null_text {
                &w.input.null_text
            } else {
                &input.text
            },
        );
        for (i, feature) in input.features.iter().enumerate() {
            set(
                layout::span(l.features, feature.len() * i, feature.len()),
                feature,
            );
        }
        set(
            l.views,
            &input.views.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        );
        for (i, rope) in [&dit.video_rope, &dit.action_rope].into_iter().enumerate() {
            set(
                l.ropes[i],
                &coefficients(rope, l.shape.rows[i], dit.cfg.head_width()),
            );
        }
        // RoPE coefficients stay F32 through rotation, even for BF16 models.
        let range = (l.text.offset - l.conditioning.offset) / 4
            ..(l.features.end() - l.conditioning.offset) / 4;
        let active: Vec<_> = input
            .observed
            .iter()
            .map(|&bit| f32::from(!bit))
            .chain(input.action_valid.iter().map(|&bit| f32::from(bit)))
            .collect();
        set(l.active, &active);
        let [video, action] = initial_state(input, dit.cfg.video_dim);
        set(layout::span(l.state, 0, video.len()), &video);
        set(layout::span(l.state, video.len(), action.len()), &action);
        dit.precision.round(&mut values[range]);
        self.graph.ops().write_f32(l.conditioning, &values)?;
        self.counts = Counts::default();
        self.profile = tracing().then(|| Profile {
            start_reused: self.graph.reused_buffers(),
            ..Profile::default()
        });
        self.graph.stats.hits = 0;
        self.graph.stats.streamed = 0;
        self.graph.stats.uploads = 0;
        self.graph.stats.copies = 0;
        Ok(())
    }

    // The dot contract is decided for one original, untiled projection
    // before batching invariant conditioning across sampling steps.
    fn bind(
        &mut self,
        m: &Matrix<'_>,
        rows: usize,
        repeated: bool,
        pool: &ComputePool,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let binding = m.binding();
        let spec = binding
            .graph_spec(rows, self.bf16)
            .map_err(|e| VulkanError::UnsupportedShape(e.to_string()))?;
        let start = self.profile.as_ref().map(|_| Instant::now());
        self.graph
            .bind(binding.weight, spec, pool, self.keep_all || repeated)?;
        if let (Some(profile), Some(start)) = (&mut self.profile, start) {
            profile.bind += start.elapsed();
        }
        Ok(())
    }

    fn submit(
        &mut self,
        cfg: &Config,
        step: usize,
        record: impl FnOnce(&mut Recording<'_>) -> Result<()>,
    ) -> Result<Cost> {
        let cmd = self.graph.begin()?;
        let before = self.graph.ops().recorded_dispatch_count();
        let mut counts = Counts::default();
        record(&mut Recording {
            workspace: self,
            cfg,
            step,
            cmd: &cmd,
            counts: &mut counts,
        })?;
        let start = Instant::now();
        cmd.submit_and_wait()?;
        let elapsed = start.elapsed();
        if let Some(profile) = &mut self.profile {
            profile.submit_wait += elapsed;
        }
        self.counts.submissions += 1;
        self.counts.linears += counts.linears;
        self.counts.attention += counts.attention;
        self.graph.finish_stage()?;
        Ok(Cost {
            elapsed,
            dispatches: self.graph.ops().recorded_dispatch_count() - before,
        })
    }

    pub fn sample(
        &mut self,
        dit: &Dit<'_>,
        w: &Weights<'_>,
        pool: &ComputePool,
        input: &Input,
        grids: [&Grid; 2],
    ) -> Result<Prediction> {
        self.begin_request(dit, w, input, &grids[VIDEO].levels, &grids[ACTION].levels)?;
        let mut state = vec![0.0; self.layout.state.size / 4];
        #[cfg(feature = "parity-trace")]
        let trace_steps = crate::parity_trace::enabled("motubrain2.sample.video")
            || crate::parity_trace::enabled("motubrain2.sample.action");
        #[cfg(not(feature = "parity-trace"))]
        let trace_steps = false;
        for step in 0..input.steps {
            // The uniform sampler divides velocity by the step count directly.
            // Shifted intervals use the same BF16-rounded grid as the CPU.
            let deltas = (!grids[VIDEO].deltas.is_empty()).then(|| grids.map(|g| g.deltas[step]));
            self.forward(dit.cfg, w, pool, step, deltas)?;
            if trace_steps || step + 1 == input.steps {
                self.graph
                    .ops()
                    .read_f32_into(self.layout.state, &mut state)?;
                let (video, action) = state.split_at(input.video.len());
                check_state(dit.cfg, step, video, action).map_err(VulkanError::InitFailed)?;
            }
        }
        let (video, action) = state.split_at(input.video.len());
        Ok(prediction(dit.cfg, video, action))
    }

    fn forward(
        &mut self,
        cfg: &Config,
        w: &Weights<'_>,
        pool: &ComputePool,
        step: usize,
        deltas: Option<[f32; 2]>,
    ) -> Result<()> {
        // Recheck at a fence boundary, including on a warm HTTP request.
        // Account for the cache as reclaimable even when the heap is over budget.
        let available = self
            .graph
            .ops()
            .device()
            .available_device_bytes(self.graph.stats.resident_bytes);
        let budget = self.memory.budget(available, self.limit);
        self.graph.set_budget(budget)?;
        self.keep_all = budget >= self.memory.total;
        #[cfg(feature = "parity-trace")]
        let trace_blocks = [
            "motubrain2.block.video",
            "motubrain2.block.action",
            "motubrain2.block.text",
        ]
        .into_iter()
        .any(crate::parity_trace::enabled);
        #[cfg(not(feature = "parity-trace"))]
        let trace_blocks = false;
        let mut first = 0;
        while first < self.stages.len() {
            let end = self.bind_batch(w, pool, step, first, trace_blocks)?;
            let cost = self.submit(cfg, step, |r| {
                for index in first..end {
                    match r.workspace.stages[index].0 {
                        Stage::Inputs => r.inputs(w)?,
                        Stage::Layer(i) => r.block(&w.blocks[i], i)?,
                        Stage::Outputs => {
                            r.heads(w)?;
                            r.euler(false, deltas)?;
                        }
                    }
                }
                Ok(())
            })?;
            self.measure_batch(first, end, cost);
            #[cfg(feature = "parity-trace")]
            if trace_blocks {
                if let Stage::Layer(i) = self.stages[first].0 {
                    self.trace_block(cfg, i)?;
                }
            }
            first = end;
        }
        self.graph.release_spare();
        if let Some(profile) = &self.profile {
            let s = self.graph.stats;
            eprintln!("motubrain2 graph step={} submissions={} cache_hits={} uploads={} streamed={} resident_bytes={} budget={} bind_us={} submit_wait_us={} reused_buffers={} weight_copies={}",
                step + 1, self.counts.submissions, s.hits, s.uploads, s.streamed, s.resident_bytes,
                budget, profile.bind.as_micros(), profile.submit_wait.as_micros(),
                self.graph.reused_buffers() - profile.start_reused, s.copies);
        }
        Ok(())
    }

    pub fn counts(&self) -> (usize, usize) {
        (self.counts.linears, self.counts.attention)
    }

    #[cfg(feature = "parity-trace")]
    fn trace_block(&self, cfg: &Config, layer: usize) -> Result<()> {
        let l = &self.layout;
        for (i, name) in [
            "motubrain2.block.video",
            "motubrain2.block.action",
            "motubrain2.block.text",
        ]
        .into_iter()
        .enumerate()
        {
            if l.shape.rows[i] > 0 && crate::parity_trace::enabled(name) {
                let mut values = vec![0.0; l.shape.rows[i] * cfg.width];
                let region = layout::span(l.tokens, l.shape.start(i) * cfg.width, values.len());
                self.graph.ops().read_f32_into(region, &mut values)?;
                super::trace(name, Some(layer), cfg.width, &values);
            }
        }
        Ok(())
    }
}

fn tracing() -> bool {
    std::env::var_os("RMI_COMPUTE_TRACE").is_some()
}

fn coefficients(rope: &Rope, rows: usize, head: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * head * 3);
    for row in 0..rows {
        for axis in &rope.axes {
            let half = axis.width / 2;
            for i in 0..axis.width {
                let pos = row * half + i % half;
                let pair = axis.offset + (i + half) % axis.width;
                let sin = if i < half {
                    -axis.sin[pos]
                } else {
                    axis.sin[pos]
                };
                out.extend([axis.cos[pos], sin, pair as f32]);
            }
        }
        for i in (out.len() / 3 - row * head)..head {
            out.extend([1.0, 0.0, i as f32]);
        }
    }
    out
}
