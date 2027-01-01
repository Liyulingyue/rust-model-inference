//! Resident MiniCPM5 execution using the shared Vulkan operator arena.

use super::{
    config::Config,
    expert::{self, ExpertLayerBindings, GateUp},
    session::Prediction,
    weights::{Ffn, Mlp, Model},
};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::scratchpad::KvFormat;
use crate::ops::kernel::Weight;
use crate::vulkan::dense::UploadedBuffers;
use crate::vulkan::file_weights::{FileWeights, WeightRange};
use crate::vulkan::ops::{
    f32_region, region, ArenaRegion, CachedAttentionRegions, CachedAttentionShape, DeviceSampling,
    ExpertWindow, GpuMatmulSpec, MoeAccumulation, OperatorBindings, Qwen3Ops, SamplingRegions,
    SigmoidMoeRegions, TokenCommands,
};
use crate::vulkan::{VulkanContext, VulkanError};
use std::{
    collections::HashMap,
    mem::size_of,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

pub(super) struct DeviceSession {
    ops: Qwen3Ops<'static>,
    weights: Arc<DeviceWeights>,
    expert_window: Option<ExpertWindow>,
    layout: Layout,
    layers: Vec<LayerBindings>,
    output_norm: OperatorBindings,
    head: OperatorBindings,
    embedding: OperatorBindings,
    theta_step: f32,
    policy: ComputePolicy,
    submission_budget: SubmissionBudget,
}

// Expert pages may be evicted even during decode. After a slow submission,
// isolate layers for one model pass before trying larger batches again.
struct SubmissionBudget {
    single_layer_remaining: usize,
    dispatch_limit: usize,
}

impl SubmissionBudget {
    fn new(long_recordings: bool) -> Self {
        Self {
            single_layer_remaining: 0,
            // Some drivers silently drop the tail of a long recording.
            // Keep a margin below their observed ~230 dispatch boundary.
            dispatch_limit: if long_recordings { 1024 } else { 128 },
        }
    }

    fn should_flush(&self, pending: usize, cold: bool, rows: usize) -> bool {
        // A prefill dispatch touches more experts than a decode dispatch.
        // Keep even a warm prefill bounded when the working set has paged out.
        let limit = match rows {
            0 | 1 => self.dispatch_limit,
            2..=8 => self.dispatch_limit.min(224),
            _ => self.dispatch_limit.min((224 * 8 / rows).max(32)),
        };
        pending > 0 && (pending >= limit || cold || self.single_layer_remaining > 0)
    }

    fn observe(&mut self, elapsed: Duration, layers: usize, recorded_layers: usize, rows: usize) {
        // A normal multi-layer prefill can take longer than an entire
        // decode pass. Keep the 250 ms trigger for decode and individual
        // layers, and never give a prefill recording more than one second.
        let units = recorded_layers.min(rows).clamp(1, 4);
        if elapsed >= Duration::from_millis(250 * units as u64) {
            self.single_layer_remaining = layers;
        } else {
            self.single_layer_remaining = self.single_layer_remaining.saturating_sub(1);
        }
    }
}

#[test]
fn cold_and_slow_submissions_are_bounded_but_warm_requests_can_batch() {
    let mut budget = SubmissionBudget::new(true);
    assert!(!budget.should_flush(0, true, 8));
    assert!(budget.should_flush(1, true, 8));
    assert!(!budget.should_flush(128, false, 8));
    assert!(budget.should_flush(224, false, 8));
    assert!(!budget.should_flush(800, false, 1));
    assert!(budget.should_flush(1024, false, 1));
    assert!(SubmissionBudget::new(false).should_flush(128, false, 1));
    assert!(budget.should_flush(32, false, 64));
    budget.observe(Duration::from_millis(400), 28, 10, 8);
    assert!(!budget.should_flush(1, false, 8));
    budget.observe(Duration::from_millis(250), 28, 28, 1);
    for _ in 0..28 {
        assert!(budget.should_flush(1, false, 1));
        budget.observe(Duration::from_millis(2), 28, 1, 1);
    }
    assert!(!budget.should_flush(1, false, 1));
    budget.observe(Duration::from_secs(1), 28, 10, 8);
    assert!(budget.should_flush(1, false, 8));
}

/// Device allocations shared by every request for this immutable model.
pub(super) struct DeviceWeights {
    // Upload alone does not fault in the expert pages. Only a completed
    // forward pass makes subsequent sessions eligible for wider submissions.
    warm: AtomicBool,
    windowed: bool,
    buffers: UploadedBuffers,
    file: FileWeights,
    by_storage: HashMap<(usize, usize), WeightRange>,
}

impl DeviceWeights {
    fn key(bytes: &[u8]) -> (usize, usize) {
        (bytes.as_ptr() as usize, bytes.len())
    }

    fn upload(
        model: &Model,
        context: &'static VulkanContext,
        storage: &[&[u8]],
        windowed: bool,
    ) -> Result<Self, VulkanError> {
        let mut buffers = UploadedBuffers::new(context);
        let mapping = model.mapped_file().filter(|_| {
            std::env::var("RMI_MINICPM5_MAPPED_WEIGHTS")
                .ok()
                .is_none_or(|value| value == "1")
        });
        let file = FileWeights::new(context, mapping, storage)?;
        let mut by_storage = HashMap::new();
        for bytes in storage {
            if let std::collections::hash_map::Entry::Vacant(slot) =
                by_storage.entry(Self::key(bytes))
            {
                slot.insert(if let Some(view) = file.range(bytes) {
                    view
                } else {
                    let buffer = buffers.upload_parallel(bytes)?;
                    (buffer, 0, buffer.size)
                });
            }
        }
        Ok(Self {
            warm: AtomicBool::new(false),
            windowed,
            buffers,
            file,
            by_storage,
        })
    }

    fn get(&self, bytes: &[u8]) -> Result<WeightRange, VulkanError> {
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
        // Norms are decoded F32 vectors owned separately from the file.
        let (buffer, offset, _) = self.get(bytemuck::cast_slice(values))?;
        debug_assert_eq!(offset, 0);
        ops.bind_buffers(&[buffer])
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

struct Projection {
    bindings: OperatorBindings,
    outputs: [(ArenaRegion, usize, usize); 2],
    count: usize,
}

struct LayerBindings {
    attn_norm: OperatorBindings,
    qkvg: Vec<Projection>,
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
    sampling: SamplingRegions,
    q8: ArenaRegion,
    scales: ArenaRegion,
    sums: ArenaRegion,
    size: usize,
}

fn multiply(a: usize, b: usize) -> Result<usize, VulkanError> {
    a.checked_mul(b).ok_or(VulkanError::OutOfMemory)
}

/// The routed-expert window is an explicit memory/bandwidth trade-off.
/// Default off; when `RMI_MINICPM5_EXPERT_WINDOW=1`, the user opts into
/// staging selected experts through the window instead of uploading all of
/// them. No device or memory-budget heuristic enables it automatically.
fn expert_window_requested() -> bool {
    expert_window_requested_from(std::env::var("RMI_MINICPM5_EXPERT_WINDOW").ok().as_deref())
}

fn expert_window_requested_from(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "true" | "on"))
}

#[test]
fn expert_window_is_explicitly_opted_in() {
    assert!(!expert_window_requested_from(None));
    assert!(!expert_window_requested_from(Some("0")));
    assert!(!expert_window_requested_from(Some("")));
    assert!(expert_window_requested_from(Some("1")));
    assert!(expert_window_requested_from(Some("true")));
    assert!(expert_window_requested_from(Some("on")));
}

/// Divide, refusing a zero divisor and a remainder.
fn divide(a: usize, b: usize) -> Result<usize, VulkanError> {
    if b == 0 || !a.is_multiple_of(b) {
        return Err(VulkanError::UnsupportedShape(
            "MiniCPM5 expert storage does not split into experts".into(),
        ));
    }
    Ok(a / b)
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
        let routed = f32_region(
            &mut cursor,
            multiply(max_rows, multiply(cfg.selected, h)?)?.max(attention.partial_words()?),
        )?;
        let mut attention_layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            attention_layers.push(CachedAttentionRegions {
                q,
                new_k,
                new_v,
                output,
                gate,
                partials: Some(routed),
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
            vocab.checked_add(2).ok_or(VulkanError::OutOfMemory)?,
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
            routed,
            logits,
            sampling: SamplingRegions::new(&mut cursor, vocab)?,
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
        ops.bind_weight_ranges_mode(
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
    window: Option<&ExpertWindow>,
) -> Result<MlpBindings, VulkanError> {
    let [g, u, d] = match window {
        Some(window) => window.ranges(ops)?,
        None => [
            weights.get(gate.bytes)?,
            weights.get(up.bytes)?,
            weights.get(down.bytes)?,
        ],
    };
    let gate_up = if gate.spec == up.spec {
        GateUp::Group(ops.bind_weight_ranges_mode(
            &[g, u],
            &[gate.spec.format; 2],
            gate.spec.mode,
        )?)
    } else {
        GateUp::Separate(
            ops.bind_weight_ranges_mode(&[g], &[gate.spec.format], gate.spec.mode)?,
            ops.bind_weight_ranges_mode(&[u], &[up.spec.format], up.spec.mode)?,
        )
    };
    Ok(MlpBindings {
        gate_up,
        down: ops.bind_weight_ranges_mode(&[d], &[down.spec.format], down.spec.mode)?,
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
        // The window is opt-in: no memory or device heuristic decides for
        // the user. `RMI_MINICPM5_EXPERT_WINDOW=1` forces the bounded window
        // (cache_limit = 0) when routed experts exist; otherwise all expert
        // weights stay resident.
        let cache_limit = if expert_window_requested() {
            0
        } else {
            u64::MAX
        };
        Self::with_cache_limit(
            model,
            context,
            policy,
            kv_format,
            capacity,
            max_rows,
            cache_limit,
        )
    }

    pub(super) fn with_cache_limit(
        model: &Model,
        context: &'static VulkanContext,
        policy: ComputePolicy,
        kv_format: KvFormat,
        capacity: usize,
        max_rows: usize,
        cache_limit: u64,
    ) -> Result<Self, VulkanError> {
        let started = Instant::now();
        let cfg = &model.config;
        let vocab = model.weights.head().n_out;
        let head = Matrix::new(model.weights.head())?;
        let embedding = Matrix::new(&model.weights.embedding)?;
        let mut layout = Layout::new(cfg, capacity, max_rows, vocab, kv_format)?;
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
                        let mut router = Matrix::new(&experts.router)?;
                        router.spec = router.spec.for_router(cfg.hidden);
                        (
                            routed,
                            Some(router),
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
        let mut cached = model.device_weights.lock().map_err(|_| {
            VulkanError::InitFailed("MiniCPM5 device weight cache was poisoned".into())
        })?;
        let mut storage = Vec::new();
        let windowed = if let Some(weights) = cached.as_ref() {
            weights.windowed
        } else {
            storage.push(head.bytes);
            if embedding.bytes.as_ptr() != head.bytes.as_ptr() {
                storage.push(embedding.bytes);
            }
            storage.push(bytemuck::cast_slice(&model.weights.output_norm));
            for (layer, plan) in model.weights.layers.iter().zip(&plans) {
                storage.push(bytemuck::cast_slice(&layer.attn_norm));
                storage.push(bytemuck::cast_slice(&layer.ffn_norm));
                storage.extend(
                    plan.qkvg
                        .into_iter()
                        .chain([plan.attn_output])
                        .chain(plan.ffn.into_iter().filter(|_| plan.router.is_none()))
                        .chain(plan.router)
                        .chain(plan.shared.into_iter().flatten())
                        .map(|matrix| matrix.bytes),
                );
            }
            let fixed = storage.len();
            for plan in plans.iter().filter(|p| p.router.is_some()) {
                storage.extend(plan.ffn.map(|m| m.bytes));
            }
            let total = storage.iter().try_fold(layout.size as u64, |sum, data| {
                sum.checked_add(data.len() as u64)
                    .ok_or(VulkanError::OutOfMemory)
            })?;
            let windowed = storage.len() > fixed && total > cache_limit;
            if windowed {
                storage.truncate(fixed);
            }
            windowed
        };
        let expert_window = if windowed {
            let mut capacities = [0; 3];
            for plan in plans.iter().filter(|p| p.router.is_some()) {
                for (size, matrix) in capacities.iter_mut().zip(plan.ffn) {
                    *size = (*size).max(matrix.bytes.len());
                }
            }
            // One row selects `cfg.selected` distinct experts, so sizing the
            // window to one row keeps the space at `selected` slots instead
            // of the layer's whole expert storage. Forward stages rows in
            // chunks that fit this capacity.
            let expert_bytes = [
                divide(capacities[0], cfg.experts)?,
                divide(capacities[1], cfg.experts)?,
                divide(capacities[2], cfg.experts)?,
            ];
            Some(ExpertWindow::new(
                context,
                &mut layout.size,
                expert_bytes,
                cfg.experts,
                cfg.selected,
            )?)
        } else {
            None
        };
        if layout.size > limit {
            return Err(VulkanError::UnsupportedShape(
                "MiniCPM5 resident arena exceeds device storage buffer range".into(),
            ));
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
            .checked_add(4)
            .ok_or(VulkanError::OutOfMemory)?;
        let mut ops = Qwen3Ops::new_device_local_with_size(context, layout.size, descriptors)?;
        ops.enable_paired_k_quants();
        ops.enable_native_activations();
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
            None => Arc::new(DeviceWeights::upload(model, context, &storage, windowed)?),
        };
        let upload_ms = upload_started.elapsed().as_secs_f64() * 1000.0;
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut biases = Vec::new();
        for (layer, plan) in model.weights.layers.iter().zip(plans) {
            let attn_norm = weights.norm(&mut ops, &layer.attn_norm)?;
            let ffn_norm = weights.norm(&mut ops, &layer.ffn_norm)?;
            let [q, k, v, gate] = plan.qkvg;
            let attention = layout.attention_layers[layers.len()];
            let mut qkvg = Vec::with_capacity(4);
            // Pair equal-width outputs to avoid dispatching Q-sized grids
            // for the much narrower K/V projections. Mixed formats still
            // reuse the normalized activation in the shared recorder.
            for ([a, b], [x, y], width) in [
                (
                    [q, gate],
                    [attention.q, attention.gate.unwrap()],
                    cfg.query_width(),
                ),
                ([k, v], [attention.new_k, attention.new_v], cfg.kv_width()),
            ] {
                let pair = [(x, width, width * 4), (y, width, width * 4)];
                if a.spec == b.spec {
                    let buffers = [weights.get(a.bytes)?, weights.get(b.bytes)?];
                    qkvg.push(Projection {
                        bindings: ops.bind_weight_ranges_mode(
                            &buffers,
                            &[a.spec.format; 2],
                            a.spec.mode,
                        )?,
                        outputs: pair,
                        count: 2,
                    });
                } else {
                    for (matrix, output) in [(a, pair[0]), (b, pair[1])] {
                        qkvg.push(Projection {
                            bindings: matrix.bind(&mut ops, &weights)?,
                            outputs: [output; 2],
                            count: 1,
                        });
                    }
                }
            }
            let attn_output = plan.attn_output.bind(&mut ops, &weights)?;
            let window = expert_window.as_ref().filter(|_| plan.router.is_some());
            let mlp = bind_mlp(&mut ops, &weights, plan.ffn, window)?;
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
                            .map(|mlp| bind_mlp(&mut ops, &weights, mlp, None))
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
        let embedding = embedding.bind(&mut ops, &weights)?;
        let reused = cached.is_some();
        cached.get_or_insert_with(|| Arc::clone(&weights));
        if windowed && !reused {
            eprintln!(
                "[GPU] MiniCPM5 expert_window=true, staging selected weights per layer to bound unified memory"
            );
        }
        if std::env::var_os("RMI_COMPUTE_TRACE").is_some() {
            let init_ms = started.elapsed().as_secs_f64() * 1000.0;
            let mapped_bytes = weights.file.bytes();
            eprintln!("compute requested={policy:?} graph=resident weight_reused={reused} upload_ms={upload_ms:.3} init_ms={init_ms:.3} mapped_bytes={mapped_bytes} expert_window={windowed}");
        }
        Ok(Self {
            ops,
            weights,
            expert_window,
            layout,
            layers,
            output_norm,
            head,
            embedding,
            theta_step: cfg.rope_base.powf(-2.0 / cfg.head_dim as f32),
            policy,
            submission_budget: SubmissionBudget::new(context.is_apple_integrated()),
        })
    }

    pub(super) fn forward(
        &mut self,
        model: &Model,
        tokens: &[u32],
        base: usize,
        project_logits: bool,
        sample: Option<DeviceSampling>,
    ) -> Result<Option<Prediction>, VulkanError> {
        let cfg = &model.config;
        let h = cfg.hidden;
        let rows = tokens.len();
        let layout = &self.layout;
        // The normalization scratch is free until the first layer.
        if rows > 1 {
            self.ops
                .write_f32(layout.norm, bytemuck::cast_slice(tokens))?;
        }
        let mut commands = TokenCommands::begin(self.ops.context())?;
        let cold = !self.weights.warm.load(Ordering::Relaxed);
        self.ops.record_embedding_rope(
            &commands,
            self.embedding,
            layout.norm,
            tokens[0],
            layout.hidden,
            layout.rope,
            model.weights.embedding.n_out,
            h,
            cfg.head_dim,
            self.theta_step,
            base,
            rows,
        )?;
        let mut chunk_start = self.ops.recorded_dispatch_count();
        let mut first_layer = 0;
        let mut has_routed_experts = false;
        for (index, (layer, &attention)) in
            self.layers.iter().zip(&layout.attention_layers).enumerate()
        {
            #[cfg(feature = "parity-trace")]
            let checkpoint = |commands: &mut TokenCommands<'_>,
                              fields: &[(&'static str, ArenaRegion, usize)]|
             -> Result<(), VulkanError> {
                let mut submitted = false;
                for &(name, region, width) in fields {
                    // Early attention checkpoints mirror the host path. Keep
                    // router values at every layer to locate a top-k divergence.
                    let router = matches!(
                        name,
                        "minicpm5_moe.ffn_moe_probs"
                            | "minicpm5_moe.ffn_moe_probs_biased"
                            | "minicpm5_moe.ffn_moe_topk"
                    );
                    if (index >= 3 && !router) || !crate::parity_trace::enabled(name) {
                        continue;
                    }
                    if !submitted {
                        // The host reads what this submission writes.
                        commands.host_reads_arena();
                        commands.submit_and_reopen()?;
                        submitted = true;
                    }
                    let mut values = vec![0.0; rows * width];
                    commands.read_f32_region(&self.ops, region, &mut values)?;
                    if name == "minicpm5_moe.ffn_moe_topk" {
                        for id in &mut values {
                            *id = id.to_bits() as f32;
                        }
                    }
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
            self.ops.record_shared_input_projections(
                &commands,
                layout.norm,
                layout.q8,
                layout.scales,
                layout.sums,
                layout.q8,
                layout.scales,
                h,
                rows,
                layer.qkvg.iter().map(|projection| {
                    (projection.bindings, &projection.outputs[..projection.count])
                }),
            )?;
            #[cfg(feature = "parity-trace")]
            checkpoint(
                &mut commands,
                &[
                    ("minicpm5_moe.attn_norm", layout.norm, h),
                    ("minicpm5_moe.Qcur", attention.q, q),
                    ("minicpm5_moe.Kcur", attention.new_k, cfg.kv_width()),
                    ("minicpm5_moe.Vcur", attention.new_v, cfg.kv_width()),
                    ("minicpm5_moe.attn_gate_proj", attention.gate.unwrap(), q),
                ],
            )?;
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
                &[
                    ("minicpm5_moe.Qcur_rope", attention.q, q),
                    ("minicpm5_moe.Kcur_rope", attention.new_k, cfg.kv_width()),
                    ("minicpm5_moe.attn_gated", attention.output, q),
                ],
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
            checkpoint(
                &mut commands,
                &[
                    ("minicpm5_moe.attn_o_proj", layout.projected, h),
                    ("minicpm5_moe.ffn_inp", layout.hidden, h),
                ],
            )?;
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
            checkpoint(&mut commands, &[("minicpm5_moe.ffn_norm", layout.norm, h)])?;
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
                    self.ops.record_sigmoid_moe_route(
                        &commands,
                        regions,
                        cfg.experts,
                        cfg.selected,
                        cfg.scale,
                        cfg.normalize,
                        rows,
                    )?;
                    #[cfg(feature = "parity-trace")]
                    checkpoint(
                        &mut commands,
                        &[
                            ("minicpm5_moe.ffn_moe_logits", regions.logits, cfg.experts),
                            ("minicpm5_moe.ffn_moe_probs", regions.probs, cfg.experts),
                            (
                                "minicpm5_moe.ffn_moe_probs_biased",
                                regions.selection,
                                cfg.experts,
                            ),
                            ("minicpm5_moe.ffn_moe_topk", regions.ids, cfg.selected),
                        ],
                    )?;
                    if let Some(window) = &mut self.expert_window {
                        let Ffn::Moe(experts) = &model.weights.layers[index].ffn else {
                            return Err(VulkanError::InitFailed(
                                "missing routed expert storage".into(),
                            ));
                        };
                        let slots = window.capacity();
                        let rows_per_stage = window.rows_per_stage(cfg.selected)?;
                        let mut row = 0;
                        while row < rows {
                            let stage_rows = rows_per_stage.min(rows - row);
                            let ids = regions
                                .ids
                                .shifted(multiply(multiply(row, cfg.selected)?, size_of::<f32>())?);
                            window.stage(
                                &mut commands,
                                &self.ops,
                                ids,
                                multiply(stage_rows, cfg.selected)?,
                                experts.routed_storage,
                            )?;
                            first_layer = index;
                            chunk_start = self.ops.recorded_dispatch_count();
                            expert::Layout {
                                input: layout
                                    .norm
                                    .shifted(multiply(row, multiply(h, size_of::<f32>())?)?),
                                ids,
                                gate: layout.gate,
                                up: layout.up,
                                routed: layout.routed.shifted(multiply(
                                    multiply(row, multiply(cfg.selected, h)?)?,
                                    size_of::<f32>(),
                                )?),
                                q8: layout.q8,
                                scales: layout.scales,
                                sums: layout.sums,
                            }
                            .record(
                                &self.ops,
                                &mut commands,
                                &routed,
                                cfg,
                                slots,
                                stage_rows,
                                cold,
                            )?;
                            row += stage_rows;
                        }
                    } else {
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
                            cfg.experts,
                            rows,
                            cold,
                        )?;
                    }
                    #[cfg(feature = "parity-trace")]
                    checkpoint(
                        &mut commands,
                        &[("minicpm5_moe.expert_rows", layout.routed, h * cfg.selected)],
                    )?;
                    if let Some(shared) = shared {
                        self.mlp(&commands, shared, layout.shared, cfg.shared_width, h, rows)?;
                    }
                    self.ops.record_weighted_moe_reduce(
                        &commands,
                        layout.hidden,
                        layout.routed,
                        regions.weights,
                        shared.map(|_| layout.shared),
                        h,
                        cfg.selected,
                        rows,
                        MoeAccumulation::Fused,
                    )?;
                    has_routed_experts = true;
                }
            }
            #[cfg(feature = "parity-trace")]
            if crate::parity_trace::enabled("minicpm5_moe.hidden") {
                // The host reads what this submission writes.
                commands.host_reads_arena();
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
                first_layer = index + 1;
                continue;
            }
            let pending = self.ops.recorded_dispatch_count() - chunk_start;
            if (index + 1 < self.layers.len() || project_logits)
                && self.submission_budget.should_flush(pending, cold, rows)
            {
                let started = Instant::now();
                commands.submit_and_reopen()?;
                self.submission_budget.observe(
                    started.elapsed(),
                    self.layers.len(),
                    index + 1 - first_layer,
                    rows,
                );
                first_layer = index + 1;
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
        if let Some(step) = sample {
            self.ops.record_sampling(
                &commands,
                layout.sampling,
                layout.logits,
                layout.router.status,
                vocab,
                step,
            )?;
        }
        let started = Instant::now();
        // The host reads what this submission writes.
        commands.host_reads_arena();
        commands.submit_and_wait()?;
        self.weights.warm.store(true, Ordering::Relaxed);
        self.submission_budget.observe(
            started.elapsed(),
            self.layers.len(),
            self.layers.len() - first_layer,
            rows,
        );

        self.policy
            .trace("minicpm5_moe.embedding_rope", UsedBackend::Vulkan, rows);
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
        self.policy
            .trace("minicpm5_moe.lm_head", UsedBackend::Vulkan, 1);
        if sample.is_some() {
            let mut result = [0.0; 2];
            self.ops.read_f32_into(layout.router.status, &mut result)?;
            check_status(result[0])?;
            let id = result[1].to_bits();
            if id != u32::MAX {
                if id as usize >= vocab {
                    return Err(VulkanError::InitFailed(
                        "MiniCPM5 sampled an invalid token".into(),
                    ));
                }
                self.policy
                    .trace("minicpm5_moe.sample", UsedBackend::Vulkan, 1);
                #[cfg(feature = "parity-trace")]
                if crate::parity_trace::enabled("minicpm5_moe.logits") {
                    let mut raw = vec![0.0; vocab];
                    self.ops.read_f32_into(layout.logits, &mut raw)?;
                    super::session::trace(
                        "minicpm5_moe.logits",
                        None,
                        base + rows - 1,
                        &[vocab],
                        &raw,
                    );
                }
                return Ok(Some(Prediction::Token(id)));
            }
        }
        let mut logits = vec![0.0; vocab + 1];
        self.ops.read_f32_into(layout.logits, &mut logits)?;
        check_status(logits.pop().unwrap())?;
        if sample.is_some() {
            self.policy
                .trace("minicpm5_moe.sample_readback", UsedBackend::Vulkan, 1);
            self.policy
                .trace("minicpm5_moe.sample_boundary", UsedBackend::Cpu, 1);
        }
        if logits.iter().any(|value| !value.is_finite()) {
            return Err(VulkanError::InitFailed(
                "MiniCPM5 produced non-finite logits".into(),
            ));
        }
        Ok(Some(Prediction::Logits(logits)))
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
            .record_silu_mul_rows_into(commands, l.gate, l.up, l.gate, ffn, rows, false)?;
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

    #[cfg(test)]
    pub(super) fn expert_window_slots(&self) -> Option<usize> {
        self.expert_window.as_ref().map(ExpertWindow::capacity)
    }
}

fn check_status(status: f32) -> Result<(), VulkanError> {
    match status.to_bits() {
        0 => Ok(()),
        bits if bits & 1 != 0 => Err(VulkanError::InitFailed(
            "MiniCPM5 produced non-finite router scores".into(),
        )),
        _ => Err(VulkanError::InitFailed(
            "MiniCPM5 produced non-finite logits".into(),
        )),
    }
}
