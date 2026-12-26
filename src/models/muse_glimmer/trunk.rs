#[cfg(feature = "parity-trace")]
use super::trace;
use super::{tensor_shape, ARCH};
use crate::compute::{linear::LinearExecutor, ComputePolicy, UsedBackend};
use crate::core::scratchpad::{KvCache, KvFormat};
use crate::core::tensor::{load_f32_tensor_flat, load_weight_any, MetaValue, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::models::llama::trunk::forward::run_attention_chunked;
use crate::ops::nn::{checked_len, Linear};
use crate::ops::{
    rms_norm, rms_norm_inplace, rms_unit_inplace, rope_norm, sigmoid_inplace, vec_add_into,
    vec_mul_inplace,
};
use std::{ops::Range, sync::Arc};

const POST_NORM_EPS: f32 = 1e-8;

pub(super) struct Config {
    pub hidden: usize,
    pub context: usize,
    vocab: usize,
    ff: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    rope: f32,
    window: usize,
    sliding: Vec<bool>,
    logit_scale: f32,
    softcap: f32,
}

impl Config {
    fn read(source: &dyn TensorSource, vocab: usize) -> Result<Self, String> {
        if source
            .metadata("general.architecture")
            .and_then(MetaValue::to_string_val)
            != Some(ARCH)
        {
            return Err(format!("Expected GGUF architecture {ARCH}"));
        }
        let dim = |key: &str| {
            let key = format!("{ARCH}.{key}");
            source
                .metadata(&key)
                .and_then(MetaValue::to_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("Missing or invalid {key}"))
        };
        let positive = |key: &str| {
            let key = format!("{ARCH}.{key}");
            source
                .metadata(&key)
                .and_then(MetaValue::to_f64)
                .map(|v| v as f32)
                .filter(|&v| v.is_finite() && v > 0.0)
                .ok_or_else(|| format!("Missing or invalid {key}"))
        };
        let layers = dim("block_count")?;
        let heads = dim("attention.head_count")?;
        let kv_heads = dim("attention.head_count_kv")?;
        let head_dim = dim("attention.key_length")?;
        if head_dim != dim("attention.value_length")? || head_dim % 2 != 0 || heads % kv_heads != 0
        {
            return Err(format!("{ARCH}: invalid attention head dimensions"));
        }
        if source
            .metadata("muse-glimmer.rope.dimension_count")
            .is_some()
            && dim("rope.dimension_count")? != head_dim
        {
            return Err("Muse Glimmer requires full-head RoPE on its sliding layers".into());
        }
        checked_len("query width", &[heads, head_dim])?;
        let sliding = source
            .metadata("muse-glimmer.attention.sliding_window_pattern")
            .and_then(MetaValue::to_arr)
            .filter(|pattern| pattern.len() == layers)
            .and_then(|pattern| {
                pattern
                    .iter()
                    .map(|v| match v {
                        MetaValue::Bool(is_sliding) => Some(*is_sliding),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or(
                "muse-glimmer.attention.sliding_window_pattern must contain one bool per layer",
            )?;
        let rope = if source.metadata("muse-glimmer.rope.freq_base_swa").is_some() {
            positive("rope.freq_base_swa")?
        } else {
            positive("rope.freq_base")?
        };
        Ok(Self {
            hidden: dim("embedding_length")?,
            context: dim("context_length")?,
            vocab,
            ff: dim("feed_forward_length")?,
            heads,
            kv_heads,
            head_dim,
            eps: positive("attention.layer_norm_rms_epsilon")?,
            rope,
            window: dim("attention.sliding_window")?,
            sliding,
            logit_scale: positive("logit_scale")?,
            softcap: positive("final_logit_softcapping")?,
        })
    }
}

pub(super) fn linear<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    shape: &[usize],
    output: usize,
    bias: Option<&str>,
) -> Result<Linear<'a>, String> {
    tensor_shape(source, name, shape)?;
    let input = checked_len(name, &shape[..shape.len() - 1])?;
    let weight = load_weight_any(source, name, input, output, None)?;
    let bias = bias.map(|name| vector(source, name, output)).transpose()?;
    Linear::from_weight(weight, bias)
}

pub(super) fn vector(
    source: &dyn TensorSource,
    name: &str,
    width: usize,
) -> Result<Vec<f32>, String> {
    tensor_shape(source, name, &[width])?;
    load_f32_tensor_flat(source, name, width)
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    gate: Linear<'a>,
    attn_out: Linear<'a>,
    post_attn: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Linear<'a>,
    ffn_up: Linear<'a>,
    ffn_down: Linear<'a>,
    post_ffn: Vec<f32>,
}

impl<'a> Layer<'a> {
    fn linears(&self) -> [&Linear<'a>; 8] {
        [
            &self.q,
            &self.k,
            &self.v,
            &self.gate,
            &self.attn_out,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
    }
}

pub(super) struct Model<'a> {
    pub cfg: Config,
    embedding: Linear<'a>,
    layers: Vec<Layer<'a>>,
    output_norm: Vec<f32>,
    output: Linear<'a>,
}

impl<'a> Model<'a> {
    pub fn load(source: &'a dyn TensorSource, vocab: usize) -> Result<Self, String> {
        let cfg = Config::read(source, vocab)?;
        let Config {
            hidden,
            ff,
            heads,
            kv_heads,
            head_dim,
            ..
        } = cfg;
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        let embedding = linear(source, "token_embd.weight", &[hidden, vocab], vocab, None)?;
        let output = linear(source, "output.weight", &[hidden, vocab], vocab, None)?;
        let output_norm = vector(source, "output_norm.weight", hidden)?;
        let layers = (0..cfg.sliding.len())
            .map(|i| {
                let matrix = |name: &str, input, output| {
                    linear(
                        source,
                        &format!("blk.{i}.{name}.weight"),
                        &[input, output],
                        output,
                        None,
                    )
                };
                let norm =
                    |name: &str, width| vector(source, &format!("blk.{i}.{name}.weight"), width);
                Ok(Layer {
                    attn_norm: norm("attn_norm", hidden)?,
                    q: matrix("attn_q", hidden, q_width)?,
                    k: matrix("attn_k", hidden, kv_width)?,
                    v: matrix("attn_v", hidden, kv_width)?,
                    q_norm: norm("attn_q_norm", head_dim)?,
                    k_norm: norm("attn_k_norm", head_dim)?,
                    gate: matrix("attn_gate", hidden, q_width)?,
                    attn_out: matrix("attn_output", q_width, hidden)?,
                    post_attn: norm("post_attention_norm", hidden)?,
                    ffn_norm: norm("ffn_norm", hidden)?,
                    ffn_gate: matrix("ffn_gate", hidden, ff)?,
                    ffn_up: matrix("ffn_up", hidden, ff)?,
                    ffn_down: matrix("ffn_down", ff, hidden)?,
                    post_ffn: norm("post_ffw_norm", hidden)?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self {
            cfg,
            embedding,
            layers,
            output_norm,
            output,
        })
    }

    pub fn executor(
        &self,
        policy: ComputePolicy,
        pool: Arc<ComputePool>,
        batch: usize,
    ) -> Result<LinearExecutor<'_, 'a>, String> {
        let bindings = self
            .layers
            .iter()
            .flat_map(Layer::linears)
            .chain(std::iter::once(&self.output))
            .map(Linear::binding)
            .collect();
        LinearExecutor::new_with_prepared_lowbit_device(policy, bindings, batch, pool)
            .map_err(|e| format!("{ARCH} projections: {e}"))
    }

    pub fn embed(&self, id: u32, row: &mut [f32]) -> Result<(), String> {
        self.embedding.embedding_lookup(id, row)
    }
}

// On the negative tail, exp(-x) overflows while SiLU(x) is still representable.
fn stable_silu(gate: f32) -> f32 {
    let z = (-gate.abs()).exp();
    let numerator = if gate < 0.0 { gate * z } else { gate };
    numerator / (1.0 + z)
}

struct Cache {
    data: KvCache,
    len: usize,
    capacity: usize,
    window: usize,
}

impl Cache {
    fn new(format: KvFormat, capacity: usize, window: usize, width: usize) -> Result<Self, String> {
        checked_len("Muse Glimmer KV cache", &[capacity, width, 2])?;
        let data = match format {
            KvFormat::F32 => KvCache::new_f32(1, capacity, width),
            KvFormat::F16 => KvCache::new_f16(1, capacity, width),
        };
        Ok(Self {
            data,
            len: 0,
            capacity,
            window,
        })
    }

    /// Make room at a chunk boundary, keeping the history visible to its first query.
    fn append(&mut self, k: &[f32], v: &[f32], width: usize) -> usize {
        let rows = k.len() / width;
        let keep = if self.len + rows > self.capacity {
            self.len.min(self.window - 1)
        } else {
            self.len
        };
        let from = (self.len - keep) * width..self.len * width;
        let dst = keep * width..(keep + rows) * width;
        match &mut self.data {
            KvCache::F32(cache) => {
                if keep != self.len {
                    cache.k.copy_within(from.clone(), 0);
                    cache.v.copy_within(from, 0);
                }
                cache.k[dst.clone()].copy_from_slice(k);
                cache.v[dst].copy_from_slice(v);
            }
            KvCache::F16(cache) => {
                if keep != self.len {
                    cache.k.copy_within(from.clone(), 0);
                    cache.v.copy_within(from, 0);
                }
                for (out, &value) in cache.k[dst.clone()].iter_mut().zip(k) {
                    *out = half::f16::from_f32(value).to_bits();
                }
                for (out, &value) in cache.v[dst].iter_mut().zip(v) {
                    *out = half::f16::from_f32(value).to_bits();
                }
            }
        }
        self.len = keep + rows;
        keep
    }
}

pub(super) struct Session<'m, 'a> {
    model: &'m Model<'a>,
    linear: LinearExecutor<'m, 'a>,
    pool: Arc<ComputePool>,
    position: usize,
    capacity: usize,
    batch: usize,
    cache: Vec<Cache>,
}

impl<'m, 'a> Session<'m, 'a> {
    pub fn new(
        model: &'m Model<'a>,
        policy: ComputePolicy,
        format: KvFormat,
        pool: Arc<ComputePool>,
        batch: usize,
        capacity: usize,
    ) -> Result<Self, String> {
        let cfg = &model.cfg;
        if batch == 0 || capacity == 0 || capacity > cfg.context {
            return Err("Invalid Muse Glimmer session capacity or batch".into());
        }
        let linear = model.executor(policy, pool.clone(), batch)?;
        let cache = cfg
            .sliding
            .iter()
            .map(|&sliding| {
                let window = if sliding { cfg.window } else { 0 };
                let slots = if sliding {
                    capacity.min(window.saturating_add(batch.max(128)))
                } else {
                    capacity
                };
                Cache::new(format, slots, window, cfg.kv_heads * cfg.head_dim)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            model,
            linear,
            pool,
            position: 0,
            capacity,
            batch,
            cache,
        })
    }

    pub fn forward(
        &mut self,
        tokens: &[u32],
        media: &[(Range<usize>, Vec<f32>)],
    ) -> Result<Vec<f32>, String> {
        let cfg = &self.model.cfg;
        let rows = tokens.len();
        if rows == 0
            || self
                .position
                .checked_add(rows)
                .is_none_or(|n| n > self.capacity)
        {
            return Err("Muse Glimmer forward exceeds session capacity or has no rows".into());
        }
        let mut patches = media.iter().peekable();
        let mut logits = Vec::new();
        for (chunk, ids) in tokens.chunks(self.batch).enumerate() {
            let mut x = vec![0.0; ids.len() * cfg.hidden];
            for (i, (&id, row)) in ids.iter().zip(x.chunks_exact_mut(cfg.hidden)).enumerate() {
                let pos = chunk * self.batch + i;
                if let Some((span, embeddings)) =
                    patches.peek().filter(|(span, _)| span.contains(&pos))
                {
                    let start = (pos - span.start) * cfg.hidden;
                    row.copy_from_slice(&embeddings[start..start + cfg.hidden]);
                    if pos + 1 == span.end {
                        patches.next();
                    }
                } else {
                    self.model.embed(id, row)?;
                }
            }
            logits = self.forward_chunk(x, ids.len(), chunk + 1 == rows.div_ceil(self.batch))?;
        }
        Ok(logits)
    }

    fn forward_chunk(
        &mut self,
        mut x: Vec<f32>,
        rows: usize,
        logits: bool,
    ) -> Result<Vec<f32>, String> {
        let Model {
            cfg,
            layers,
            output,
            output_norm,
            ..
        } = self.model;
        let Config {
            hidden,
            heads,
            kv_heads,
            head_dim,
            eps,
            rope,
            ..
        } = *cfg;
        let q_width = heads * head_dim;
        let kv_width = kv_heads * head_dim;
        for row in x.chunks_exact_mut(hidden) {
            rms_unit_inplace(row, eps);
        }
        #[cfg(feature = "parity-trace")]
        trace("muse-glimmer.embd_norm", None, rows, &x);
        let mut normalized = vec![0.0; x.len()];
        let exec = &mut self.linear;
        for (index, (layer, cache)) in layers.iter().zip(&mut self.cache).enumerate() {
            let _ = index;
            #[cfg(feature = "parity-trace")]
            let trace_layer = index <= 4;
            for (row, out) in x
                .chunks_exact(hidden)
                .zip(normalized.chunks_exact_mut(hidden))
            {
                rms_norm(row, &layer.attn_norm, out, eps);
            }
            let [mut q, mut k, v, gate] = Linear::forward_group(
                [&layer.q, &layer.k, &layer.v, &layer.gate],
                exec,
                &normalized,
                rows,
            )?;
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                trace("muse-glimmer.attn_norm", Some(index), rows, &normalized);
                trace("muse-glimmer.Qcur", Some(index), rows, &q);
            }
            for (values, weight, stride) in [
                (&mut q, &layer.q_norm, q_width),
                (&mut k, &layer.k_norm, kv_width),
            ] {
                for (index, row) in values.chunks_exact_mut(stride).enumerate() {
                    for head in row.chunks_exact_mut(head_dim) {
                        rms_norm_inplace(head, weight, eps);
                    }
                    if cache.window > 0 {
                        rope_norm(row, self.position + index, head_dim, rope);
                    }
                }
            }
            let base = cache.append(&k, &v, kv_width);
            let mut attn = vec![0.0; q.len()];
            run_attention_chunked(
                &self.pool,
                &q,
                &mut attn,
                &cache.data,
                cache.capacity * kv_width,
                cache.len,
                base,
                rows,
                q_width,
                kv_width,
                heads,
                head_dim,
                head_dim,
                heads / kv_heads,
                (head_dim as f32).sqrt().recip(),
                0,
                self.pool.n_threads(),
                cache.len,
                0.0,
                cache.window,
            );
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                trace("muse-glimmer.attn_out", Some(index), rows, &attn);
            }
            let mut gate = gate;
            sigmoid_inplace(&mut gate);
            vec_mul_inplace(&gate, &mut attn);
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                trace("muse-glimmer.attn_gated", Some(index), rows, &attn);
            }
            let [mut attn] = Linear::forward_group([&layer.attn_out], exec, &attn, rows)?;
            for row in attn.chunks_exact_mut(hidden) {
                rms_norm_inplace(row, &layer.post_attn, POST_NORM_EPS);
            }
            vec_add_into(&attn, &mut x);
            for (row, out) in x
                .chunks_exact(hidden)
                .zip(normalized.chunks_exact_mut(hidden))
            {
                rms_norm(row, &layer.ffn_norm, out, eps);
            }
            let [gate, mut up] =
                Linear::forward_group([&layer.ffn_gate, &layer.ffn_up], exec, &normalized, rows)?;
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                trace("muse-glimmer.ffn_norm", Some(index), rows, &normalized);
                trace("muse-glimmer.ffn_gate", Some(index), rows, &gate);
            }
            for (value, gate) in up.iter_mut().zip(gate) {
                *value *= stable_silu(gate);
            }
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                trace("muse-glimmer.ffn_swiglu", Some(index), rows, &up);
            }
            let [mut down] = Linear::forward_group([&layer.ffn_down], exec, &up, rows)?;
            for row in down.chunks_exact_mut(hidden) {
                rms_norm_inplace(row, &layer.post_ffn, POST_NORM_EPS);
            }
            vec_add_into(&down, &mut x);
            #[cfg(feature = "parity-trace")]
            trace("muse-glimmer.l_out", Some(index), rows, &x);
        }
        self.position += rows;
        if !logits {
            return Ok(Vec::new());
        }
        let last = &mut x[(rows - 1) * hidden..];
        rms_norm_inplace(last, output_norm, eps);
        let [mut values] = Linear::forward_group([output], exec, last, 1)?;
        for value in &mut values {
            *value = (*value * cfg.logit_scale / cfg.softcap).tanh() * cfg.softcap;
        }
        exec.policy().trace(
            "muse-glimmer.linear",
            if exec.uses_vulkan() {
                UsedBackend::Vulkan
            } else {
                UsedBackend::Cpu
            },
            rows,
        );
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::checkpoint(
            "muse-glimmer.logits",
            None,
            &[cfg.vocab],
            &values,
        ));
        debug_assert_eq!(values.len(), cfg.vocab);
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_preserves_the_negative_tail() {
        for x in [-90.0_f32, -3.0, -0.01, 0.0, 0.01, 3.0, 100.0] {
            let expected = f64::from(x) / (1.0 + (-f64::from(x)).exp());
            let error = (f64::from(stable_silu(x)) - expected).abs();
            assert!(error <= 2e-6 * expected.abs());
        }
    }

    #[test]
    fn window_cache_preserves_first_queries_history_across_compaction() {
        for format in [KvFormat::F32, KvFormat::F16] {
            let mut cache = Cache::new(format, 6, 4, 1).unwrap();
            assert_eq!(
                cache.append(&[1., 2., 3., 4., 5.], &[1., 2., 3., 4., 5.], 1),
                0
            );
            assert_eq!(cache.append(&[6., 7.], &[6., 7.], 1), 3);
            assert_eq!(cache.len, 5);
            let mut attention = [0.0; 2];
            run_attention_chunked(
                &Arc::new(ComputePool::new(1)),
                &[0.0; 2],
                &mut attention,
                &cache.data,
                cache.capacity,
                cache.len,
                3,
                2,
                1,
                1,
                1,
                1,
                1,
                1,
                1.0,
                0,
                1,
                cache.len,
                0.0,
                4,
            );
            for (actual, expected) in attention.into_iter().zip([4.5, 5.5]) {
                assert!((actual - expected).abs() < 1e-5);
            }
            let keys: Vec<_> = match cache.data {
                KvCache::F32(kv) => kv.k[..5].to_vec(),
                KvCache::F16(kv) => kv.k[..5]
                    .iter()
                    .map(|&v| half::f16::from_bits(v).to_f32())
                    .collect(),
            };
            assert_eq!(keys.len(), 5);
            for (actual, expected) in keys.iter().zip([3., 4., 5., 6., 7.]) {
                assert!((actual - expected).abs() < 1e-5);
            }
        }
    }
}
