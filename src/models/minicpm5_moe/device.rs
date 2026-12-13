//! Resident MiniCPM5 execution using the shared Vulkan operator arena.

use super::{
    config::Config,
    expert::{self, ExpertLayerBindings, GateUp},
    weights::{Ffn, Mlp, Model},
};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::scratchpad::KvFormat;
use crate::ops::kernel::Weight;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::ops::{
    f32_region, fill_rope_neox, region, ArenaRegion, CachedAttentionRegions, CachedAttentionShape,
    GpuMatmulSpec, OperatorBindings, Qwen3Ops, SigmoidMoeRegions, TokenCommands,
};
use crate::vulkan::{GpuBuffer, VulkanContext, VulkanError};
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

pub(super) struct DeviceSession {
    ops: Qwen3Ops<'static>,
    _weights: Arc<DeviceWeights>,
    layout: Layout,
    layers: Vec<LayerBindings>,
    output_norm: OperatorBindings,
    head: OperatorBindings,
    embedding: Vec<f32>,
    rope: Vec<f32>,
    policy: ComputePolicy,
    submission_budget: SubmissionBudget,
}

// Expert pages may be evicted even during decode. After a slow submission,
// isolate layers for one model pass before trying larger batches again.
#[derive(Default)]
struct SubmissionBudget {
    single_layer_remaining: usize,
}

impl SubmissionBudget {
    fn should_flush(&self, pending: usize, first_chunk: bool) -> bool {
        pending >= 48 || (pending > 0 && (first_chunk || self.single_layer_remaining > 0))
    }

    fn observe(&mut self, elapsed: Duration, layers: usize) {
        if elapsed >= Duration::from_millis(250) {
            self.single_layer_remaining = layers;
        } else {
            self.single_layer_remaining = self.single_layer_remaining.saturating_sub(1);
        }
    }
}

#[test]
fn slow_decode_submission_temporarily_isolates_layers() {
    let mut budget = SubmissionBudget::default();
    assert!(!budget.should_flush(0, true));
    assert!(budget.should_flush(1, true));
    assert!(!budget.should_flush(47, false));
    assert!(budget.should_flush(48, false));
    budget.observe(Duration::from_secs(1), 28);
    for _ in 0..28 {
        assert!(budget.should_flush(1, false));
        budget.observe(Duration::from_millis(2), 28);
    }
    assert!(!budget.should_flush(1, false));
}

/// Device allocations shared by every request for this immutable model.
pub(super) struct DeviceWeights {
    buffers: UploadedBuffers,
    by_storage: HashMap<(usize, usize), GpuBuffer>,
}

impl DeviceWeights {
    fn key(bytes: &[u8]) -> (usize, usize) {
        (bytes.as_ptr() as usize, bytes.len())
    }

    fn upload(context: &'static VulkanContext, storage: &[&[u8]]) -> Result<Self, VulkanError> {
        let mut buffers = UploadedBuffers::new(context);
        let mut by_storage = HashMap::new();
        for bytes in storage {
            if let std::collections::hash_map::Entry::Vacant(slot) =
                by_storage.entry(Self::key(bytes))
            {
                slot.insert(buffers.upload_parallel(bytes)?);
            }
        }
        Ok(Self {
            buffers,
            by_storage,
        })
    }

    fn get(&self, bytes: &[u8]) -> Result<GpuBuffer, VulkanError> {
        self.by_storage
            .get(&Self::key(bytes))
            .copied()
            .ok_or_else(|| {
                VulkanError::InitFailed(
                    "MiniCPM5 device weight is missing from the upload plan".into(),
                )
            })
    }

    fn norm(
        &self,
        ops: &mut Qwen3Ops<'_>,
        values: &[f32],
    ) -> Result<OperatorBindings, VulkanError> {
        ops.bind_buffers(&[self.get(bytemuck::cast_slice(values))?])
    }
}

#[derive(Clone, Copy)]
struct MlpBindings {
    gate_up: GateUp,
    down: OperatorBindings,
}

#[derive(Clone, Copy)]
enum FfnBindings {
    Dense(MlpBindings),
    Moe {
        router: OperatorBindings,
        bias: ArenaRegion,
        routed: ExpertLayerBindings,
        shared: Option<MlpBindings>,
    },
}

struct LayerBindings {
    attn_norm: OperatorBindings,
    qkvg: [OperatorBindings; 4],
    attn_output: OperatorBindings,
    ffn_norm: OperatorBindings,
    ffn: FfnBindings,
}

struct Layout {
    hidden: ArenaRegion,
    norm: ArenaRegion,
    projected: ArenaRegion,
    rope: ArenaRegion,
    attention: CachedAttentionShape,
    attention_layers: Vec<CachedAttentionRegions>,
    gate: ArenaRegion,
    up: ArenaRegion,
    shared: ArenaRegion,
    router: SigmoidMoeRegions,
    routed: ArenaRegion,
    logits: ArenaRegion,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    size: usize,
}

fn multiply(a: usize, b: usize) -> Result<usize, VulkanError> {
    a.checked_mul(b).ok_or(VulkanError::OutOfMemory)
}

impl Layout {
    fn new(
        cfg: &Config,
        capacity: usize,
        max_rows: usize,
        vocab: usize,
        format: KvFormat,
    ) -> Result<Self, VulkanError> {
        let attention = CachedAttentionShape::new(
            capacity,
            max_rows,
            None,
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim,
            format,
        )?;
        let mut cursor = 0;
        let rows = |cursor: &mut usize, width| f32_region(cursor, multiply(max_rows, width)?);
        let h = cfg.hidden;
        let q = rows(&mut cursor, cfg.query_width())?;
        let new_k = rows(&mut cursor, cfg.kv_width())?;
        let new_v = rows(&mut cursor, cfg.kv_width())?;
        let output = rows(&mut cursor, cfg.query_width())?;
        let gate = Some(rows(&mut cursor, cfg.query_width())?);
        let mut attention_layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            attention_layers.push(CachedAttentionRegions {
                q,
                new_k,
                new_v,
                output,
                gate,
                k: f32_region(&mut cursor, attention.cache_words())?,
                v: f32_region(&mut cursor, attention.cache_words())?,
            });
        }
        let ff = cfg
            .dense_width
            .max(cfg.shared_width)
            .max(multiply(cfg.selected, cfg.expert_width)?);
        let widest_in = h.max(cfg.query_width()).max(ff);
        // Keep a sticky router status word after the logits, so decoding
        // reads both in one transfer even after an unprojected prefill chunk.
        let logits = f32_region(
            &mut cursor,
            vocab.checked_add(1).ok_or(VulkanError::OutOfMemory)?,
        )?;
        let status = logits.shifted(multiply(vocab, 4)?);
        let router = SigmoidMoeRegions {
            logits: rows(&mut cursor, cfg.experts)?,
            probs: rows(&mut cursor, cfg.experts)?,
            selection: rows(&mut cursor, cfg.experts)?,
            ids: rows(&mut cursor, cfg.selected)?,
            weights: rows(&mut cursor, cfg.selected)?,
            bias: f32_region(
                &mut cursor,
                multiply(cfg.layers - cfg.dense_layers, cfg.experts)?,
            )?,
            status,
        };
        Ok(Self {
            hidden: rows(&mut cursor, h)?,
            norm: rows(&mut cursor, h)?,
            projected: rows(&mut cursor, h)?,
            rope: rows(&mut cursor, cfg.head_dim)?,
            attention,
            attention_layers,
            gate: rows(&mut cursor, ff)?,
            up: rows(&mut cursor, ff)?,
            shared: rows(&mut cursor, h)?,
            router,
            routed: rows(&mut cursor, multiply(cfg.selected, h)?)?,
            logits,
            q8: region(&mut cursor, multiply(max_rows, widest_in)?)?,
            scales: rows(&mut cursor, widest_in.div_ceil(32))?,
            sums: rows(&mut cursor, widest_in.div_ceil(32))?,
            size: cursor,
        })
    }
}

#[derive(Clone, Copy)]
struct Matrix<'w> {
    bytes: &'w [u8],
    spec: GpuMatmulSpec,
}

impl<'w> Matrix<'w> {
    fn new(weight: &'w Weight<'_>) -> Result<Self, VulkanError> {
        Ok(Self {
            bytes: weight.kernel.weight_bytes().ok_or_else(|| {
                VulkanError::UnsupportedShape("MiniCPM5 weight has no packed storage".into())
            })?,
            spec: GpuMatmulSpec::prepared(weight)?,
        })
    }

    fn selected(weight: &Weight<'_>, bytes: &'w [u8]) -> Result<Self, VulkanError> {
        let spec = GpuMatmulSpec::prepared(weight)?;
        if !spec.format.supports_prepared_expert_selection() {
            return Err(VulkanError::UnsupportedShape(format!(
                "MiniCPM5 {:?} expert weights have no selected device projection",
                weight.ggml_type
            )));
        }
        Ok(Self { bytes, spec })
    }

    fn bind(
        self,
        ops: &mut Qwen3Ops<'_>,
        weights: &DeviceWeights,
    ) -> Result<OperatorBindings, VulkanError> {
        ops.bind_weight_buffers_mode(
            &[weights.get(self.bytes)?],
            &[self.spec.format],
            self.spec.mode,
        )
    }
}

fn mlp_matrices<'w>(mlp: &'w Mlp<'_>) -> Result<[Matrix<'w>; 3], VulkanError> {
    Ok([
        Matrix::new(&mlp.gate)?,
        Matrix::new(&mlp.up)?,
        Matrix::new(&mlp.down)?,
    ])
}

fn bind_mlp(
    ops: &mut Qwen3Ops<'_>,
    weights: &DeviceWeights,
    [gate, up, down]: [Matrix<'_>; 3],
) -> Result<MlpBindings, VulkanError> {
    let gate_up = if gate.spec == up.spec {
        let buffers = [weights.get(gate.bytes)?, weights.get(up.bytes)?];
        GateUp::Group(ops.bind_weight_buffers_mode(
            &buffers,
            &[gate.spec.format; 2],
            gate.spec.mode,
        )?)
    } else {
        GateUp::Separate(gate.bind(ops, weights)?, up.bind(ops, weights)?)
    };
    Ok(MlpBindings {
        gate_up,
        down: down.bind(ops, weights)?,
    })
}

struct WeightPlan<'w> {
    qkvg: [Matrix<'w>; 4],
    attn_output: Matrix<'w>,
    ffn: [Matrix<'w>; 3],
    router: Option<Matrix<'w>>,
    shared: Option<[Matrix<'w>; 3]>,
}

impl DeviceSession {
    pub(super) fn new(
        model: &Model,
        context: &'static VulkanContext,
        policy: ComputePolicy,
        kv_format: KvFormat,
        capacity: usize,
        max_rows: usize,
    ) -> Result<Self, VulkanError> {
        let started = Instant::now();
        let cfg = &model.config;
        let vocab = model.weights.head().n_out;
        let head = Matrix::new(model.weights.head())?;
        let layout = Layout::new(cfg, capacity, max_rows, vocab, kv_format)?;
        let plans: Vec<_> = model
            .weights
            .layers
            .iter()
            .map(|layer| {
                let (ffn, router, shared) = match &layer.ffn {
                    Ffn::Dense(mlp) => (mlp_matrices(mlp)?, None, None),
                    Ffn::Moe(experts) => {
                        let first = &experts.routed[0];
                        let [gate, up, down] = experts.routed_storage;
                        let routed = [
                            Matrix::selected(&first.gate, gate)?,
                            Matrix::selected(&first.up, up)?,
                            Matrix::selected(&first.down, down)?,
                        ];
                        (
                            routed,
                            Some(Matrix::new(&experts.router)?),
                            experts.shared.as_ref().map(mlp_matrices).transpose()?,
                        )
                    }
                };
                Ok(WeightPlan {
                    qkvg: [
                        Matrix::new(&layer.q)?,
                        Matrix::new(&layer.k)?,
                        Matrix::new(&layer.v)?,
                        Matrix::new(&layer.attn_gate)?,
                    ],
                    attn_output: Matrix::new(&layer.attn_out)?,
                    ffn,
                    router,
                    shared,
                })
            })
            .collect::<Result<_, VulkanError>>()?;

        let limit = context.max_storage_buffer_range();
        if layout.size > limit {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 resident arena exceeds device storage buffer range".into(),
            ));
        }
        let mut cached = model.device_weights.lock().map_err(|_| {
            VulkanError::InitFailed("MiniCPM5 device weight cache was poisoned".into())
        })?;
        let mut storage = Vec::new();
        if cached.is_none() {
            storage.push(head.bytes);
            storage.push(bytemuck::cast_slice(&model.weights.output_norm));
            for (layer, plan) in model.weights.layers.iter().zip(&plans) {
                storage.push(bytemuck::cast_slice(&layer.attn_norm));
                storage.push(bytemuck::cast_slice(&layer.ffn_norm));
                storage.extend(
                    plan.qkvg
                        .into_iter()
                        .chain([plan.attn_output])
                        .chain(plan.ffn)
                        .chain(plan.router)
                        .chain(plan.shared.into_iter().flatten())
                        .map(|matrix| matrix.bytes),
                );
            }
        }
        let arena_copies = if context.is_discrete() { 2 } else { 1 };
        let mut bytes = multiply(layout.size, arena_copies)? as u64;
        for data in &storage {
            let padded = data.len().checked_add(19).ok_or(VulkanError::OutOfMemory)? & !3;
            if padded > limit {
                return Err(VulkanError::UnsupportedShape(
                    "MiniCPM5 resident weight exceeds device storage buffer range".into(),
                ));
            }
            bytes = bytes
                .checked_add(padded as u64)
                .ok_or(VulkanError::OutOfMemory)?;
        }
        // Leave space for descriptors, the current upload and other model runs.
        let heap = context.device_heap_bytes();
        let available = heap
            .saturating_sub(heap / 8)
            .saturating_sub(context.compute_stats().live_allocation_bytes);
        if bytes > available {
            return Err(VulkanError::UnsupportedShape(format!(
                "MiniCPM5 resident graph needs {bytes} bytes, device budget is {available} bytes"
            )));
        }
        let descriptors = multiply(cfg.layers, 14)?
            .checked_add(3)
            .ok_or(VulkanError::OutOfMemory)?;
        let mut ops = Qwen3Ops::new_device_local_with_size(context, layout.size, descriptors)?;
        let upload_started = Instant::now();
        let weights = match cached.as_ref() {
            Some(weights) if std::ptr::eq(weights.buffers.context(), context) => {
                Arc::clone(weights)
            }
            Some(_) => {
                return Err(VulkanError::UnsupportedShape(
                    "MiniCPM5 weights are resident on a different device".into(),
                ))
            }
            None => Arc::new(DeviceWeights::upload(context, &storage)?),
        };
        let upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut biases = Vec::new();
        for (layer, plan) in model.weights.layers.iter().zip(plans) {
            let attn_norm = weights.norm(&mut ops, &layer.attn_norm)?;
            let ffn_norm = weights.norm(&mut ops, &layer.ffn_norm)?;
            let [q, k, v, gate] = plan.qkvg;
            let qkvg = [
                q.bind(&mut ops, &weights)?,
                k.bind(&mut ops, &weights)?,
                v.bind(&mut ops, &weights)?,
                gate.bind(&mut ops, &weights)?,
            ];
            let attn_output = plan.attn_output.bind(&mut ops, &weights)?;
            let mlp = bind_mlp(&mut ops, &weights, plan.ffn)?;
            let ffn = match (&layer.ffn, plan.router) {
                (Ffn::Moe(experts), Some(router)) => {
                    let bias = layout.router.bias.shifted(multiply(biases.len(), 4)?);
                    biases.extend_from_slice(&experts.bias);
                    FfnBindings::Moe {
                        router: router.bind(&mut ops, &weights)?,
                        bias,
                        routed: ExpertLayerBindings::new(
                            mlp.gate_up,
                            mlp.down,
                            plan.ffn.map(|m| m.spec),
                        ),
                        shared: plan
                            .shared
                            .map(|mlp| bind_mlp(&mut ops, &weights, mlp))
                            .transpose()?,
                    }
                }
                _ => FfnBindings::Dense(mlp),
            };
            layers.push(LayerBindings {
                attn_norm,
                qkvg,
                attn_output,
                ffn_norm,
                ffn,
            });
        }
        ops.write_f32(layout.router.bias, &biases)?;
        ops.write_f32(layout.router.status, &[0.0])?;
        let output_norm = weights.norm(&mut ops, &model.weights.output_norm)?;
        let head = head.bind(&mut ops, &weights)?;
        let reused = cached.is_some();
        cached.get_or_insert_with(|| Arc::clone(&weights));
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            let init_ms = started.elapsed().as_secs_f64() * 1000.0;
            eprintln!("compute requested={policy:?} graph=resident weight_reused={reused} upload_ms={upload_ms:.3} init_ms={init_ms:.3}");
        }
        Ok(Self {
            ops,
            _weights: weights,
            layout,
            layers,
            output_norm,
            head,
            embedding: vec![0.0; multiply(max_rows, cfg.hidden)?],
            rope: vec![0.0; multiply(max_rows, cfg.head_dim)?],
            policy,
            submission_budget: SubmissionBudget::default(),
        })
    }

    pub(super) fn forward(
        &mut self,
        model: &Model,
        tokens: &[u32],
        base: usize,
        project_logits: bool,
    ) -> Result<Option<Vec<f32>>, VulkanError> {
        let cfg = &model.config;
        let h = cfg.hidden;
        let rows = tokens.len();
        let layout = &self.layout;
        let input = &mut self.embedding[..rows * h];
        for (&token, row) in tokens.iter().zip(input.chunks_exact_mut(h)) {
            model.weights.embedding.embedding_lookup(token, row);
        }
        let rope = &mut self.rope[..rows * cfg.head_dim];
        for (i, coefficients) in rope.chunks_exact_mut(cfg.head_dim).enumerate() {
            fill_rope_neox(coefficients, base + i, cfg.rope_base);
        }
        self.ops.write_f32(layout.hidden, input)?;
        self.ops.write_f32(layout.rope, rope)?;

        let mut commands = TokenCommands::begin(self.ops.context())?;
        let mut chunk_start = self.ops.recorded_dispatch_count();
        let mut has_routed_experts = false;
        for (index, (layer, &attention)) in
            self.layers.iter().zip(&layout.attention_layers).enumerate()
        {
            #[cfg(feature = "parity-trace")]
            let checkpoint = |commands: &mut TokenCommands<'_>,
                              name,
                              region,
                              width|
             -> Result<(), VulkanError> {
                if index < 3 && crate::parity_trace::enabled(name) {
                    commands.submit_and_reopen()?;
                    let mut values = vec![0.0; rows * width];
                    commands.read_f32_region(&self.ops, region, &mut values)?;
                    super::session::trace(name, Some(index), base, &[rows, width], &values);
                }
                Ok(())
            };
            self.ops.record_rms_norm_rows(
                &commands,
                layer.attn_norm,
                layout.hidden,
                layout.norm,
                h,
                cfg.norm_eps,
                rows,
                h,
                h,
            )?;
            let q = cfg.query_width();
            let kv = cfg.kv_width();
            let outputs = [
                (attention.q, q),
                (attention.new_k, kv),
                (attention.new_v, kv),
                (attention.gate.unwrap(), q),
            ];
            for (&weight, (output, width)) in layer.qkvg.iter().zip(outputs) {
                self.project(
                    &commands,
                    weight,
                    layout.norm,
                    &[(output, width, width * 4)],
                    h,
                    rows,
                    h,
                )?;
            }
            self.ops.record_rope_neox_rows(
                &commands,
                attention.q,
                attention.new_k,
                cfg.heads,
                cfg.kv_heads,
                cfg.head_dim,
                layout.rope,
                rows,
            )?;
            self.ops
                .record_cached_attention(&commands, layout.attention, attention, base, rows)?;
            #[cfg(feature = "parity-trace")]
            checkpoint(
                &mut commands,
                "minicpm5_moe.attn_gated",
                attention.output,
                q,
            )?;
            self.project(
                &commands,
                layer.attn_output,
                attention.output,
                &[(layout.projected, h, h * 4)],
                q,
                rows,
                q,
            )?;
            self.ops
                .record_add_rows(&commands, layout.hidden, layout.projected, h, rows)?;
            #[cfg(feature = "parity-trace")]
            checkpoint(&mut commands, "minicpm5_moe.ffn_inp", layout.hidden, h)?;
            self.ops.record_rms_norm_rows(
                &commands,
                layer.ffn_norm,
                layout.hidden,
                layout.norm,
                h,
                cfg.norm_eps,
                rows,
                h,
                h,
            )?;
            #[cfg(feature = "parity-trace")]
            checkpoint(&mut commands, "minicpm5_moe.ffn_norm", layout.norm, h)?;
            match layer.ffn {
                FfnBindings::Dense(mlp) => {
                    self.mlp(&commands, mlp, layout.projected, cfg.dense_width, h, rows)?;
                    self.ops.record_add_rows(
                        &commands,
                        layout.hidden,
                        layout.projected,
                        h,
                        rows,
                    )?;
                }
                FfnBindings::Moe {
                    router,
                    bias,
                    routed,
                    shared,
                } => {
                    let regions = SigmoidMoeRegions {
                        bias,
                        ..layout.router
                    };
                    self.project(
                        &commands,
                        router,
                        layout.norm,
                        &[(regions.logits, cfg.experts, cfg.experts * 4)],
                        h,
                        rows,
                        h,
                    )?;
                    #[cfg(feature = "parity-trace")]
                    checkpoint(
                        &mut commands,
                        "minicpm5_moe.ffn_moe_logits",
                        regions.logits,
                        cfg.experts,
                    )?;
                    self.ops.record_sigmoid_moe_route(
                        &commands,
                        regions,
                        cfg.experts,
                        cfg.selected,
                        cfg.scale,
                        cfg.normalize,
                        rows,
                    )?;
                    expert::Layout {
                        input: layout.norm,
                        ids: regions.ids,
                        gate: layout.gate,
                        up: layout.up,
                        routed: layout.routed,
                        q8: layout.q8,
                        scales: layout.scales,
                        sums: layout.sums,
                    }
                    .record(
                        &self.ops,
                        &mut commands,
                        &routed,
                        cfg,
                        rows,
                        base == 0,
                    )?;
                    #[cfg(feature = "parity-trace")]
                    checkpoint(
                        &mut commands,
                        "minicpm5_moe.expert_rows",
                        layout.routed,
                        h * cfg.selected,
                    )?;
                    if let Some(shared) = shared {
                        self.mlp(&commands, shared, layout.shared, cfg.shared_width, h, rows)?;
                    }
                    self.ops.record_nemotron_moe_reduce(
                        &commands,
                        layout.hidden,
                        layout.routed,
                        regions.weights,
                        layout.shared,
                        h,
                        cfg.selected,
                        rows,
                        shared.is_some(),
                    )?;
                    has_routed_experts = true;
                }
            }
            #[cfg(feature = "parity-trace")]
            if crate::parity_trace::enabled("minicpm5_moe.hidden") {
                commands.submit_and_reopen()?;
                let mut values = vec![0.0; rows * h];
                // Staged copies must reuse the submission guard held here.
                commands.read_f32_region(&self.ops, layout.hidden, &mut values)?;
                super::session::trace(
                    "minicpm5_moe.hidden",
                    Some(index),
                    base,
                    &[rows, h],
                    &values,
                );
                chunk_start = self.ops.recorded_dispatch_count();
                continue;
            }
            let pending = self.ops.recorded_dispatch_count() - chunk_start;
            if (index + 1 < self.layers.len() || project_logits)
                && self.submission_budget.should_flush(pending, base == 0)
            {
                let started = Instant::now();
                commands.submit_and_reopen()?;
                self.submission_budget
                    .observe(started.elapsed(), self.layers.len());
                chunk_start = self.ops.recorded_dispatch_count();
            }
        }
        let vocab = model.weights.head().n_out;
        if project_logits {
            let last = layout.hidden.shifted((rows - 1) * h * 4);
            self.ops.record_rms_norm_rows(
                &commands,
                self.output_norm,
                last,
                layout.norm,
                h,
                cfg.norm_eps,
                1,
                h,
                h,
            )?;
            self.project(
                &commands,
                self.head,
                layout.norm,
                &[(layout.logits, vocab, vocab * 4)],
                h,
                1,
                h,
            )?;
        }
        let started = Instant::now();
        commands.submit_and_wait()?;
        self.submission_budget
            .observe(started.elapsed(), self.layers.len());

        self.policy
            .trace("device_linear", UsedBackend::Vulkan, rows);
        self.policy
            .trace("minicpm5_moe.attention", UsedBackend::Vulkan, rows);
        self.policy
            .trace("minicpm5_moe.kv", UsedBackend::Vulkan, rows);
        if has_routed_experts {
            self.policy
                .trace("minicpm5_moe.route", UsedBackend::Vulkan, rows);
            self.policy
                .trace("minicpm5_moe.routed_experts", UsedBackend::Vulkan, rows);
        }
        if !project_logits {
            return Ok(None);
        }
        let mut logits = vec![0.0; vocab + 1];
        self.ops.read_f32_into(layout.logits, &mut logits)?;
        if logits.pop().unwrap().to_bits() != 0 {
            return Err(VulkanError::InitFailed(
                "MiniCPM5 produced non-finite router scores".into(),
            ));
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed(
                "MiniCPM5 produced non-finite logits".into(),
            ));
        }
        self.policy
            .trace("minicpm5_moe.lm_head", UsedBackend::Vulkan, 1);
        Ok(Some(logits))
    }

    #[allow(clippy::too_many_arguments)]
    fn project(
        &self,
        commands: &TokenCommands<'_>,
        bindings: OperatorBindings,
        input: ArenaRegion,
        outputs: &[(ArenaRegion, usize, usize)],
        input_width: usize,
        rows: usize,
        input_stride: usize,
    ) -> Result<(), VulkanError> {
        let l = &self.layout;
        self.ops.record_weight_matmul_rows(
            commands,
            bindings,
            input,
            l.q8,
            l.scales,
            l.sums,
            l.q8,
            l.scales,
            outputs,
            input_width,
            rows,
            input_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gate_up(
        &self,
        commands: &TokenCommands<'_>,
        bindings: GateUp,
        outputs: [(ArenaRegion, usize, usize); 2],
        hidden: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        match bindings {
            GateUp::Group(group) => self.project(
                commands,
                group,
                self.layout.norm,
                &outputs,
                hidden,
                rows,
                hidden,
            ),
            GateUp::Separate(gate, up) => {
                for (bindings, output) in [(gate, outputs[0]), (up, outputs[1])] {
                    self.project(
                        commands,
                        bindings,
                        self.layout.norm,
                        &[output],
                        hidden,
                        rows,
                        hidden,
                    )?;
                }
                Ok(())
            }
        }
    }

    fn mlp(
        &self,
        commands: &TokenCommands<'_>,
        bindings: MlpBindings,
        output: ArenaRegion,
        ffn: usize,
        hidden: usize,
        rows: usize,
    ) -> Result<(), VulkanError> {
        let l = &self.layout;
        self.gate_up(
            commands,
            bindings.gate_up,
            [(l.gate, ffn, ffn * 4), (l.up, ffn, ffn * 4)],
            hidden,
            rows,
        )?;
        self.ops
            .record_silu_mul_rows(commands, l.gate, l.up, ffn, rows)?;
        self.project(
            commands,
            bindings.down,
            l.gate,
            &[(output, hidden, hidden * 4)],
            ffn,
            rows,
            ffn,
        )
    }
}
