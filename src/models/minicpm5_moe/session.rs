use super::config::Config;
use super::weights::{Experts, Ffn, Mlp, Model, Weights};
use crate::compute::linear::{LinearBinding, LinearExecutor, LinearMode};
use crate::compute::{ComputePolicy, UsedBackend};
use crate::core::prefill::prefill_chunks;
use crate::core::scratchpad::{KvCache, KvFormat};
use crate::core::thread_pool::ComputePool;
use crate::ops::kernel::{PreparedRows, Weight};
use crate::ops::{
    dot_f16_f32, dot_f32, f32_to_f16, rms_norm, rms_norm_inplace, rope_neox_inplace,
    sigmoid_inplace, silu_mul_inplace, softmax_ggml_inplace, softmax_inplace, vec_mad_f16_f32,
    vec_mad_f32,
};
use std::sync::Arc;

pub(super) struct Session<'m> {
    model: &'m Model,
    backend: SessionBackend<'m>,
    capacity: usize,
    batch: usize,
    position: usize,
}

pub(super) enum Prediction {
    Logits(Vec<f32>),
    #[cfg(feature = "vulkan")]
    Token(u32),
}

enum SessionBackend<'m> {
    Host(Box<HostSession<'m>>),
    #[cfg(feature = "vulkan")]
    Device(Box<super::device::DeviceSession>),
    #[cfg(feature = "vulkan")]
    Failed,
}

struct HostSession<'m> {
    linear: LinearExecutor<'m, 'static>,
    #[cfg(feature = "vulkan")]
    expert: Option<super::expert::ExpertExecutor>,
    cpu: CpuProjection,
    cache: KvCache,
    work: Scratch,
}

struct Scratch {
    hidden: Vec<f32>,
    norm: Vec<f32>,
    projected: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    attn_gate: Vec<f32>,
    scores: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    router: Vec<f32>,
    expert_ids: Vec<usize>,
    selected: Vec<Vec<(usize, usize)>>,
    expert_input: Vec<f32>,
    expert_output: Vec<f32>,
    routed: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &Config, batch: usize) -> Result<Self, String> {
        let widest = cfg
            .dense_width
            .max(cfg.expert_width)
            .max(cfg.shared_width)
            .max(cfg.query_width())
            .max(cfg.hidden)
            .max(cfg.experts);
        let row_elements = |width| shape_len(&[batch, width]);
        row_elements(widest)?;
        let hidden = row_elements(cfg.hidden)?;
        let query = row_elements(cfg.query_width())?;
        let kv = row_elements(cfg.kv_width())?;
        let mlp = row_elements(cfg.dense_width.max(cfg.expert_width).max(cfg.shared_width))?;
        let routed = shape_len(&[batch, cfg.selected, cfg.hidden])?;
        Ok(Self {
            hidden: vec![0.0; hidden],
            norm: vec![0.0; hidden],
            projected: vec![0.0; hidden],
            q: vec![0.0; query],
            k: vec![0.0; kv],
            v: vec![0.0; kv],
            attn: vec![0.0; query],
            attn_gate: vec![0.0; query],
            scores: Vec::new(),
            gate: vec![0.0; mlp],
            up: vec![0.0; mlp],
            router: vec![0.0; row_elements(cfg.experts)?],
            expert_ids: vec![0; row_elements(cfg.experts)?],
            selected: vec![Vec::new(); cfg.experts],
            expert_input: vec![0.0; hidden],
            expert_output: vec![0.0; hidden],
            routed: vec![0.0; routed],
        })
    }
}

#[cfg(feature = "vulkan")]
fn use_device_graph(policy: ComputePolicy, setting: Option<&str>) -> bool {
    match policy {
        ComputePolicy::Cpu => false,
        ComputePolicy::Auto => setting == Some("1"),
        ComputePolicy::Vulkan => setting.is_none_or(|value| value == "1"),
    }
}

#[cfg(feature = "vulkan")]
#[test]
fn minicpm5_device_graph_default_and_overrides() {
    use ComputePolicy::*;
    for (policy, default, off, on) in [
        (Cpu, false, false, false),
        (Auto, false, false, true),
        (Vulkan, true, false, true),
    ] {
        assert_eq!(use_device_graph(policy, None), default);
        assert_eq!(use_device_graph(policy, Some("0")), off);
        assert_eq!(use_device_graph(policy, Some("1")), on);
    }
}

impl<'m> Session<'m> {
    pub(super) fn check_vulkan(model: &Model, pool: Arc<ComputePool>) -> Result<(), String> {
        trunk_linear(&model.weights, pool, ComputePolicy::Vulkan, 1).map(|_| ())
    }

    pub fn new(
        model: &'m Model,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
        kv_format: KvFormat,
        capacity: usize,
        batch: usize,
    ) -> Result<Self, String> {
        #[cfg(feature = "vulkan")]
        let device = if !crate::ops::scalar_mode()
            && use_device_graph(
                policy,
                std::env::var("RMI_MINICPM5_DEVICE_GRAPH").ok().as_deref(),
            ) {
            policy.context().map_err(|e| e.to_string())?
        } else {
            None
        };
        Self::with_device(
            model,
            pool,
            policy,
            kv_format,
            capacity,
            batch,
            #[cfg(feature = "vulkan")]
            device,
        )
    }

    pub(super) fn with_device(
        model: &'m Model,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
        kv_format: KvFormat,
        capacity: usize,
        batch: usize,
        #[cfg(feature = "vulkan")] device: Option<&'static crate::vulkan::VulkanContext>,
    ) -> Result<Self, String> {
        let cfg = &model.config;
        if capacity == 0 || capacity > cfg.context || batch == 0 || batch > capacity {
            return Err("invalid MiniCPM5 session capacity or batch size".into());
        }
        shape_len(&[cfg.layers, capacity, cfg.kv_width()])?;
        let ggml_order = std::env::var("RMI_MINICPM5_GGML_ORDER").as_deref() == Ok("1");
        if ggml_order
            && (policy != ComputePolicy::Cpu
                || kv_format != KvFormat::F32
                || crate::ops::kernel::f32_activations()
                || !crate::ops::quant::has_ggml_k_dot())
        {
            return Err(
                "MiniCPM5 GGML order requires CPU, F32 KV, packed activations and ARM NEON dotprod"
                    .into(),
            );
        }
        #[cfg(feature = "vulkan")]
        if let Some(context) = device {
            match super::device::DeviceSession::new(
                model, context, policy, kv_format, capacity, batch,
            ) {
                Ok(device) => {
                    return Ok(Self {
                        model,
                        backend: SessionBackend::Device(Box::new(device)),
                        capacity,
                        batch,
                        position: 0,
                    })
                }
                // Keep the existing host scheduler available for shapes
                // that cannot fit the resident graph. A forced graph and
                // execution errors never silently switch paths in Vulkan.
                Err(error)
                    if policy == ComputePolicy::Auto
                        || (matches!(error, crate::vulkan::VulkanError::UnsupportedShape(_))
                            && std::env::var_os("RMI_MINICPM5_DEVICE_GRAPH").is_none()) =>
                {
                    eprintln!(
                        "MiniCPM5 resident Vulkan unavailable ({error}). Using host scheduler."
                    );
                }
                Err(error) => return Err(error.to_string()),
            }
        }
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            eprintln!("compute requested=Vulkan backend=partial arch=minicpm5_moe graph=host");
        }
        let mut linear = trunk_linear(&model.weights, pool.clone(), policy, batch)?;
        let mut prepared = PreparedRows::new(batch, cfg.hidden.max(cfg.expert_width));
        if ggml_order {
            linear.use_ggml_projection_order();
            prepared.use_ggml_projection_order();
        }
        #[cfg(feature = "vulkan")]
        let expert = if cfg.dense_layers < cfg.layers
            && policy != ComputePolicy::Cpu
            && linear.uses_vulkan()
        {
            let context = linear
                .vulkan_context()
                .ok_or_else(|| "MiniCPM5 Vulkan linear has no device context".to_string())?;
            match super::expert::ExpertExecutor::new(model, context, batch) {
                Ok(expert) => Some(expert),
                Err(error) if policy == ComputePolicy::Auto => {
                    eprintln!("MiniCPM5 expert Vulkan unavailable ({error}). Using CPU experts.");
                    None
                }
                Err(error) => return Err(error.to_string()),
            }
        } else {
            None
        };
        let cpu = CpuProjection { pool, prepared };
        let cache = match kv_format {
            KvFormat::F16 => KvCache::new_f16(cfg.layers, capacity, cfg.kv_width()),
            KvFormat::F32 => KvCache::new_f32(cfg.layers, capacity, cfg.kv_width()),
        };
        Ok(Self {
            model,
            backend: SessionBackend::Host(Box::new(HostSession {
                linear,
                #[cfg(feature = "vulkan")]
                expert,
                cpu,
                cache,
                work: Scratch::new(cfg, batch)?,
            })),
            capacity,
            batch,
            position: 0,
        })
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        match self.predict(
            tokens,
            #[cfg(feature = "vulkan")]
            None,
        )? {
            Prediction::Logits(logits) => Ok(logits),
            #[cfg(feature = "vulkan")]
            Prediction::Token(_) => Err("MiniCPM5 logits request returned a sampled token".into()),
        }
    }

    pub(super) fn predict(
        &mut self,
        tokens: &[u32],
        #[cfg(feature = "vulkan")] sample: Option<crate::vulkan::ops::DeviceSampling>,
    ) -> Result<Prediction, String> {
        let mut logits = None;
        for chunk in prefill_chunks(tokens.len(), self.batch) {
            let last = chunk.end == tokens.len();
            logits = self.forward_chunk(
                &tokens[chunk],
                last,
                #[cfg(feature = "vulkan")]
                sample.filter(|_| last),
            )?;
        }
        logits.ok_or_else(|| "MiniCPM5 requires at least one input token".into())
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        project_logits: bool,
        #[cfg(feature = "vulkan")] sample: Option<crate::vulkan::ops::DeviceSampling>,
    ) -> Result<Option<Prediction>, String> {
        let base = self.position;
        let rows = tokens.len();
        if rows == 0 || rows > self.batch || rows > self.capacity - base {
            return Err("MiniCPM5 token chunk exceeds session capacity".into());
        }
        if tokens
            .iter()
            .any(|&id| id as usize >= self.model.weights.embedding.n_out)
        {
            return Err("MiniCPM5 prompt contains an invalid token ID".into());
        }
        let logits = match &mut self.backend {
            SessionBackend::Host(host) => host
                .forward_chunk(self.model, tokens, base, self.capacity, project_logits)?
                .map(Prediction::Logits),
            #[cfg(feature = "vulkan")]
            SessionBackend::Device(device) => {
                match device.forward(self.model, tokens, base, project_logits, sample) {
                    Ok(logits) => logits,
                    Err(error) => {
                        eprintln!("MiniCPM5 resident Vulkan failed at token {base} with {rows} rows ({error})");
                        // Earlier submissions can have advanced some KV layers.
                        self.backend = SessionBackend::Failed;
                        return Err(error.to_string());
                    }
                }
            }
            #[cfg(feature = "vulkan")]
            SessionBackend::Failed => return Err("MiniCPM5 Vulkan session failed".into()),
        };
        if let Some(Prediction::Logits(logits)) = &logits {
            trace(
                "minicpm5_moe.logits",
                None,
                base + rows - 1,
                &[logits.len()],
                logits,
            );
        }
        self.position += rows;
        Ok(logits)
    }
}

impl HostSession<'_> {
    fn forward_chunk(
        &mut self,
        model: &Model,
        tokens: &[u32],
        base: usize,
        capacity: usize,
        project_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let cfg = &model.config;
        let weights = &model.weights;
        let rows = tokens.len();
        let h = cfg.hidden;
        let nw = cfg.query_width();
        let kw = cfg.kv_width();
        let work = &mut self.work;
        let x = &mut work.hidden[..rows * h];
        let norm = &mut work.norm[..rows * h];
        let projected = &mut work.projected[..rows * h];
        let q = &mut work.q[..rows * nw];
        let k = &mut work.k[..rows * kw];
        let v = &mut work.v[..rows * kw];
        let attn = &mut work.attn[..rows * nw];
        let gate = &mut work.attn_gate[..rows * nw];

        for (&token, row) in tokens.iter().zip(x.chunks_exact_mut(h)) {
            weights.embedding.embedding_lookup(token, row);
        }
        for (index, layer) in weights.layers.iter().enumerate() {
            norm_rows(x, &layer.attn_norm, cfg.norm_eps, norm);
            trace_rows("minicpm5_moe.attn_norm", index, base, rows, norm);
            run_group(
                &mut self.linear,
                norm,
                rows,
                [
                    (&layer.q, q),
                    (&layer.k, k),
                    (&layer.v, v),
                    (&layer.attn_gate, gate),
                ],
            )?;
            trace_rows("minicpm5_moe.Qcur", index, base, rows, q);
            trace_rows("minicpm5_moe.Kcur", index, base, rows, k);
            trace_rows("minicpm5_moe.Vcur", index, base, rows, v);
            trace_rows("minicpm5_moe.attn_gate_proj", index, base, rows, gate);
            for (i, (q, k)) in q
                .chunks_exact_mut(nw)
                .zip(k.chunks_exact_mut(kw))
                .enumerate()
            {
                rope_neox_inplace(q, base + i, cfg.head_dim, cfg.rope_base);
                rope_neox_inplace(k, base + i, cfg.head_dim, cfg.rope_base);
            }
            trace_rows("minicpm5_moe.Qcur_rope", index, base, rows, q);
            trace_rows("minicpm5_moe.Kcur_rope", index, base, rows, k);
            attend(
                &mut self.cache,
                index * capacity * kw,
                base,
                q,
                k,
                v,
                cfg,
                layer.attn_out.needs_q8_0_activation() || layer.attn_out.uses_q8_k(),
                self.linear.ggml_projection_order(),
                &mut work.scores,
                attn,
            );
            trace_rows("minicpm5_moe.attn_out", index, base, rows, attn);
            sigmoid_inplace(gate);
            trace_rows("minicpm5_moe.attn_gate_sig", index, base, rows, gate);
            for (value, &multiplier) in attn.iter_mut().zip(gate.iter()) {
                *value *= multiplier;
            }
            trace_rows("minicpm5_moe.attn_gated", index, base, rows, attn);
            run_group(&mut self.linear, attn, rows, [(&layer.attn_out, projected)])?;
            trace_rows("minicpm5_moe.attn_o_proj", index, base, rows, projected);
            vec_mad_f32(x, projected, 1.0);
            trace_rows("minicpm5_moe.ffn_inp", index, base, rows, x);
            norm_rows(x, &layer.ffn_norm, cfg.norm_eps, norm);
            trace_rows("minicpm5_moe.ffn_norm", index, base, rows, norm);
            match &layer.ffn {
                Ffn::Dense(mlp) => run_mlp(
                    &mut self.linear,
                    mlp,
                    norm,
                    rows,
                    &mut work.gate,
                    &mut work.up,
                    projected,
                )?,
                Ffn::Moe(experts) => run_moe(
                    &mut self.linear,
                    #[cfg(feature = "vulkan")]
                    self.expert.as_mut(),
                    &mut self.cpu,
                    experts,
                    cfg,
                    norm,
                    rows,
                    index,
                    base,
                    MoeScratch {
                        gate: &mut work.gate,
                        up: &mut work.up,
                        router: &mut work.router,
                        expert_ids: &mut work.expert_ids,
                        selected: &mut work.selected,
                        expert_input: &mut work.expert_input,
                        expert_output: &mut work.expert_output,
                        routed: &mut work.routed,
                    },
                    projected,
                )?,
            }
            trace_rows("minicpm5_moe.ffn_out", index, base, rows, projected);
            vec_mad_f32(x, projected, 1.0);
            trace("minicpm5_moe.hidden", Some(index), base, &[rows, h], x);
        }
        self.linear
            .policy()
            .trace("minicpm5_moe.attention", UsedBackend::Cpu, rows);
        self.linear
            .policy()
            .trace("minicpm5_moe.kv", UsedBackend::Cpu, rows);
        let logits = if project_logits {
            let last = &mut x[(rows - 1) * h..];
            rms_norm_inplace(last, &weights.output_norm, cfg.norm_eps);
            let head = weights.head();
            let mut logits = vec![0.0; head.n_out];
            self.cpu.run_group(last, 1, [(head, &mut logits)])?;
            if logits.iter().any(|value| !value.is_finite()) {
                return Err("MiniCPM5 produced non-finite logits".into());
            }
            self.linear
                .policy()
                .trace("minicpm5_moe.lm_head", UsedBackend::Cpu, 1);
            Some(logits)
        } else {
            None
        };
        Ok(logits)
    }
}

fn shape_len(dims: &[usize]) -> Result<usize, String> {
    dims.iter()
        .try_fold(1usize, |len, dim| len.checked_mul(*dim))
        .filter(|&len| len <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| "MiniCPM5 session dimensions overflow".into())
}

fn trunk_linear<'m>(
    weights: &'m Weights<'static>,
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
    batch: usize,
) -> Result<LinearExecutor<'m, 'static>, String> {
    let mut weights_to_bind = Vec::new();
    for layer in &weights.layers {
        weights_to_bind.extend([
            &layer.q,
            &layer.k,
            &layer.v,
            &layer.attn_gate,
            &layer.attn_out,
        ]);
        let mlp = match &layer.ffn {
            Ffn::Dense(mlp) => Some(mlp),
            Ffn::Moe(experts) => {
                weights_to_bind.push(&experts.router);
                experts.shared.as_ref()
            }
        };
        if let Some(mlp) = mlp {
            weights_to_bind.extend([&mlp.gate, &mlp.up, &mlp.down]);
        }
    }
    let bindings = weights_to_bind
        .into_iter()
        .map(|weight| LinearBinding {
            weight,
            mode: LinearMode::Prepared,
        })
        .collect();
    let linear = LinearExecutor::new_with_prepared_lowbit_device(policy, bindings, batch, pool)
        .map_err(|e| e.to_string())?;
    if policy == ComputePolicy::Vulkan && !linear.uses_vulkan() {
        return Err("MiniCPM5 requires an active Vulkan linear executor in strict mode".into());
    }
    Ok(linear)
}

fn run_group<const N: usize>(
    linear: &mut LinearExecutor<'_, 'static>,
    input: &[f32],
    rows: usize,
    projections: [(&Weight<'static>, &mut [f32]); N],
) -> Result<(), String> {
    let mut ids = Vec::with_capacity(N);
    for (weight, _) in &projections {
        ids.push(linear.id_for(weight).map_err(|e| e.to_string())?);
    }
    let ids = std::array::from_fn(|i| ids[i]);
    linear
        .run_group(ids, input, rows, projections.map(|(_, out)| out))
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn norm_rows(x: &[f32], weights: &[f32], eps: f32, out: &mut [f32]) {
    for (input, output) in x
        .chunks_exact(weights.len())
        .zip(out.chunks_exact_mut(weights.len()))
    {
        rms_norm(input, weights, output, eps);
    }
}

// Each query may see the existing history and the rows up to its own position.
// RoPE is already applied to K and Q. The cache owns the requested storage
// format, and score normalization and value accumulation use F32.
#[allow(clippy::too_many_arguments)]
fn attend(
    cache: &mut KvCache,
    offset: usize,
    base: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    cfg: &Config,
    quantized_output_projection: bool,
    ggml_order: bool,
    scores: &mut Vec<f32>,
    output: &mut [f32],
) {
    let row_width = cfg.kv_width();
    let start = offset + base * row_width;
    let end = start + key.len();
    let hd = cfg.head_dim;
    let scale = 1.0 / (hd as f32).sqrt();
    let group = cfg.heads / cfg.kv_heads;
    match cache {
        KvCache::F32(cache) => {
            cache.k[start..end].copy_from_slice(key);
            cache.v[start..end].copy_from_slice(value);
        }
        KvCache::F16(cache) => {
            for (dst, &src) in cache.k[start..end].iter_mut().zip(key) {
                *dst = f32_to_f16(src);
            }
            for (dst, &src) in cache.v[start..end].iter_mut().zip(value) {
                *dst = f32_to_f16(src);
            }
        }
    }
    for (i, (q, out)) in query
        .chunks_exact(hd)
        .zip(output.chunks_exact_mut(hd))
        .enumerate()
    {
        let visible = base + i / cfg.heads + 1;
        let head = (i % cfg.heads) / group;
        let head_start = offset + head * hd;
        let padded = if quantized_output_projection {
            visible.next_multiple_of(if ggml_order { 16 } else { 4 })
        } else {
            visible
        };
        scores.resize(padded, f32::NEG_INFINITY);
        scores[visible..].fill(f32::NEG_INFINITY);
        for (j, score) in scores[..visible].iter_mut().enumerate() {
            let begin = head_start + j * row_width;
            let kv = begin..begin + hd;
            let dot = match cache {
                KvCache::F32(cache) => dot_f32(q, &cache.k[kv], hd),
                KvCache::F16(cache) => dot_f16_f32(q, &cache.k[kv], hd),
            };
            *score = dot * scale;
        }
        if quantized_output_projection {
            // One Q8_0 activation code in the released model changes when a
            // single-ULP softmax difference crosses the rounding boundary.
            // Mask out the padding before the shared ggml vector softmax so
            // partial head histories use the same exponential as full lanes.
            softmax_ggml_inplace(scores);
        } else {
            softmax_inplace(scores);
        }
        if ggml_order && quantized_output_projection {
            if let KvCache::F32(cache) = cache {
                for (d, result) in out.iter_mut().enumerate() {
                    *result = crate::ops::kernel::f32::ggml::dot_f32_ggml_stride_padded(
                        &cache.v[head_start + d..],
                        row_width,
                        scores,
                        visible,
                    );
                }
                continue;
            }
        }
        out.fill(0.0);
        for (j, &score) in scores[..visible].iter().enumerate() {
            let begin = head_start + j * row_width;
            let kv = begin..begin + hd;
            match cache {
                KvCache::F32(cache) => vec_mad_f32(out, &cache.v[kv], score),
                KvCache::F16(cache) => vec_mad_f16_f32(out, &cache.v[kv], score),
            }
        }
    }
}

struct CpuProjection {
    pool: Arc<ComputePool>,
    prepared: PreparedRows,
}

impl CpuProjection {
    fn run_group<const N: usize>(
        &mut self,
        input: &[f32],
        rows: usize,
        projections: [(&Weight<'_>, &mut [f32]); N],
    ) -> Result<(), String> {
        let _scope = ComputePolicy::Cpu.cpu_scope();
        self.prepared.prepare(
            input,
            rows,
            projections[0].0.n_in,
            projections
                .iter()
                .any(|(weight, _)| weight.needs_q8_0_activation()),
            projections.iter().any(|(weight, _)| weight.uses_q8_k()),
        )?;
        self.prepared.matmul_group(input, projections, &self.pool)
    }
}

fn run_mlp(
    linear: &mut LinearExecutor<'_, 'static>,
    mlp: &Mlp<'static>,
    input: &[f32],
    rows: usize,
    gate: &mut [f32],
    up: &mut [f32],
    output: &mut [f32],
) -> Result<(), String> {
    let count = rows * mlp.up.n_out;
    let gate = &mut gate[..count];
    let up = &mut up[..count];
    run_group(linear, input, rows, [(&mlp.gate, gate), (&mlp.up, up)])?;
    swiglu(
        linear.ggml_projection_order() && mlp.down.uses_q8_k(),
        gate,
        up,
    );
    run_group(linear, up, rows, [(&mlp.down, output)])
}

fn swiglu(ggml_order: bool, gate: &mut [f32], up: &mut [f32]) {
    if ggml_order {
        crate::ops::silu_ggml_inplace(gate);
        crate::ops::vec_mul_inplace(gate, up);
    } else {
        silu_mul_inplace(gate, up);
    }
}

struct MoeScratch<'a> {
    gate: &'a mut [f32],
    up: &'a mut [f32],
    router: &'a mut [f32],
    expert_ids: &'a mut [usize],
    selected: &'a mut [Vec<(usize, usize)>],
    expert_input: &'a mut [f32],
    expert_output: &'a mut [f32],
    routed: &'a mut [f32],
}

#[allow(clippy::too_many_arguments)]
fn run_moe(
    linear: &mut LinearExecutor<'_, 'static>,
    #[cfg(feature = "vulkan")] mut expert: Option<&mut super::expert::ExpertExecutor>,
    cpu: &mut CpuProjection,
    experts: &Experts<'static>,
    cfg: &Config,
    input: &[f32],
    rows: usize,
    layer: usize,
    base: usize,
    work: MoeScratch<'_>,
    output: &mut [f32],
) -> Result<(), String> {
    let h = cfg.hidden;
    let router = &mut work.router[..rows * cfg.experts];
    let ids = &mut work.expert_ids[..rows * cfg.experts];
    run_group(linear, input, rows, [(&experts.router, router)])?;
    trace_rows("minicpm5_moe.ffn_moe_logits", layer, base, rows, router);
    if router.iter().any(|value| !value.is_finite()) {
        return Err("MiniCPM5 produced non-finite expert logits".into());
    }
    sigmoid_inplace(router);
    trace(
        "minicpm5_moe.ffn_moe_probs",
        Some(layer),
        base,
        &[rows, cfg.experts],
        router,
    );
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled("minicpm5_moe.ffn_moe_probs_biased") {
        let scores: Vec<f32> = router
            .chunks_exact(cfg.experts)
            .flat_map(|row| row.iter().zip(&experts.bias).map(|(p, b)| p + b))
            .collect();
        trace(
            "minicpm5_moe.ffn_moe_probs_biased",
            Some(layer),
            base,
            &[rows, cfg.experts],
            &scores,
        );
    }
    for selected in work.selected.iter_mut() {
        selected.clear();
    }
    for (row, (probs, ids)) in router
        .chunks_exact_mut(cfg.experts)
        .zip(ids.chunks_exact_mut(cfg.experts))
        .enumerate()
    {
        select_experts(
            probs,
            &experts.bias,
            ids,
            cfg.selected,
            cfg.normalize,
            cfg.scale,
        )?;
        for (rank, &id) in ids[..cfg.selected].iter().enumerate() {
            work.selected[id].push((row, rank));
        }
    }
    linear
        .policy()
        .trace("minicpm5_moe.route", UsedBackend::Cpu, rows);

    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled("minicpm5_moe.ffn_moe_topk") {
        // The checkpoint format is F32. MiniCPM5 expert IDs fit exactly.
        let selected: Vec<f32> = ids
            .chunks_exact(cfg.experts)
            .flat_map(|row| row[..cfg.selected].iter().map(|&id| id as f32))
            .collect();
        trace(
            "minicpm5_moe.ffn_moe_topk",
            Some(layer),
            base,
            &[rows, cfg.selected],
            &selected,
        );
    }
    #[cfg(not(feature = "vulkan"))]
    let device_experts = false;
    #[cfg(feature = "vulkan")]
    let device_experts = if let Some(expert) = expert.as_mut() {
        let routed = &mut work.routed[..rows * cfg.selected * h];
        match expert.forward(layer, input, rows, cfg, ids, routed) {
            Ok(()) => true,
            Err(error) if linear.policy() == ComputePolicy::Auto => {
                eprintln!("MiniCPM5 expert Vulkan failed ({error}). Using CPU experts.");
                false
            }
            Err(error) => return Err(error.to_string()),
        }
    } else {
        false
    };
    if !device_experts {
        // Group prefill rows by expert so the same packed weights stay hot.
        // Every output is stored row-major with the selection rank beside the
        // row so batching cannot reorder the weighted sum.
        for (mlp, selected) in experts.routed.iter().zip(work.selected.iter()) {
            if selected.is_empty() {
                continue;
            }
            let count = selected.len();
            let gathered = &mut work.expert_input[..count * h];
            for ((row, _), dst) in selected.iter().zip(gathered.chunks_exact_mut(h)) {
                dst.copy_from_slice(&input[row * h..(row + 1) * h]);
            }
            let gate = &mut work.gate[..count * cfg.expert_width];
            let up = &mut work.up[..count * cfg.expert_width];
            cpu.run_group(gathered, count, [(&mlp.gate, gate), (&mlp.up, up)])?;
            swiglu(
                linear.ggml_projection_order() && mlp.down.uses_q8_k(),
                gate,
                up,
            );
            let down = &mut work.expert_output[..count * h];
            cpu.run_group(up, count, [(&mlp.down, down)])?;
            for (&(row, rank), src) in selected.iter().zip(down.chunks_exact(h)) {
                let start = (row * cfg.selected + rank) * h;
                work.routed[start..start + h].copy_from_slice(src);
            }
        }
    }
    #[cfg(feature = "parity-trace")]
    trace_rows(
        "minicpm5_moe.expert_rows",
        layer,
        base,
        rows,
        &work.routed[..rows * cfg.selected * h],
    );
    for (row, dst) in output.chunks_exact_mut(h).enumerate() {
        dst.fill(0.0);
        let experts = &ids[row * cfg.experts..][..cfg.selected];
        for (rank, &expert) in experts.iter().enumerate() {
            let start = (row * cfg.selected + rank) * h;
            let scale = router[row * cfg.experts + expert];
            let routed = &work.routed[start..start + h];
            if linear.ggml_projection_order() {
                // ggml scales the expert output before its separate rank-order sum.
                for (value, &projection) in dst.iter_mut().zip(routed) {
                    *value += projection * scale;
                }
            } else {
                vec_mad_f32(dst, routed, scale);
            }
        }
    }
    trace_rows("minicpm5_moe.ffn_moe_out", layer, base, rows, output);
    if let Some(shared) = &experts.shared {
        let shared_out = &mut work.expert_output[..rows * h];
        run_mlp(linear, shared, input, rows, work.gate, work.up, shared_out)?;
        trace_rows("minicpm5_moe.ffn_shexp", layer, base, rows, shared_out);
        vec_mad_f32(output, shared_out, 1.0);
    }
    linear.policy().trace(
        "minicpm5_moe.routed_experts",
        if device_experts {
            UsedBackend::Vulkan
        } else {
            UsedBackend::Cpu
        },
        rows,
    );
    Ok(())
}

pub(super) fn select_experts(
    probs: &mut [f32],
    bias: &[f32],
    ids: &mut [usize],
    selected: usize,
    normalize: bool,
    scale: f32,
) -> Result<(), String> {
    debug_assert_eq!(probs.len(), bias.len());
    debug_assert_eq!(probs.len(), ids.len());
    debug_assert!(selected > 0 && selected <= ids.len());
    if probs.iter().zip(bias).any(|(p, b)| !(p + b).is_finite()) {
        return Err("MiniCPM5 produced non-finite expert selection scores".into());
    }
    for (id, dst) in ids.iter_mut().enumerate() {
        *dst = id;
    }
    // The published bias is large enough that different sigmoid scores can
    // tie after the F32 add. Use the expert ID for reproducible selection.
    let compare = |&a: &usize, &b: &usize| {
        (probs[b] + bias[b])
            .total_cmp(&(probs[a] + bias[a]))
            .then(a.cmp(&b))
    };
    if selected < ids.len() {
        ids.select_nth_unstable_by(selected, compare);
    }
    let ids = &mut ids[..selected];
    ids.sort_unstable_by(compare);
    // Selection includes the correction bias. Coefficients are based on the
    // unbiased sigmoid scores, with the oracle's normalizer floor.
    let sum = if normalize {
        (ids.iter().map(|&id| f64::from(probs[id])).sum::<f64>() as f32)
            .max(f32::from(half::f16::MIN_POSITIVE))
    } else {
        1.0
    };
    for &id in ids.iter() {
        probs[id] = (probs[id] / sum) * scale;
    }
    Ok(())
}

pub(super) fn trace(
    name: &str,
    layer: Option<usize>,
    step: usize,
    shape: &[usize],
    values: &[f32],
) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::report(crate::parity_trace::checkpoint_at(
            name,
            layer,
            Some(step),
            shape,
            values,
        ));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, layer, step, shape, values);
}

fn trace_rows(name: &str, layer: usize, base: usize, rows: usize, values: &[f32]) {
    if layer < 3 {
        trace(
            name,
            Some(layer),
            base,
            &[rows, values.len() / rows],
            values,
        );
    }
}
