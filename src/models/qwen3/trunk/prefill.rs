use super::config::Qwen3Rope;
use super::forward::{forward_moe_token, Qwen3Input};
#[cfg(feature = "vulkan")]
use super::session::RESIDENT_LOGITS_TRACE;
use super::session::{
    validate_model_kv, validate_model_kv_range, validate_model_logits, Qwen3Session,
};
use super::util::{
    checked_generated_position, checked_product, greedy_token, validate_input_shapes,
    validate_token_ids,
};
use super::weights::Qwen3Model;
use crate::core::prefill::{checked_prefill_batch_size, prefill_chunks_with_balance};
use crate::core::scratchpad::{KvCache, KvLifecycle};
use crate::ops::kernel::{PreparedRows, Weight};
use crate::ops::rope::rope_neox_inplace;
use crate::ops::*;
#[cfg(feature = "parity-trace")]
use crate::parity_trace;
use std::ops::Range;
use std::time::{Duration, Instant};

/// The layers whose checkpoints the parity trace dumps.
///
/// The default is layer 0, which is what this trace has always dumped.
/// `RMI_QWEN3_TRACE_LAYERS` names extra layers: bisecting a divergence needs
/// the layers in between, and hardcoding one into the predicate would mean
/// editing production code to look at a different layer each time. The
/// Qwen3.5 trunk has the same switch under `RMI_QWEN35_TRACE_LAYERS`.
#[cfg(feature = "parity-trace")]
fn trace_layers() -> Vec<usize> {
    let mut layers = vec![0usize];
    if let Ok(spec) = std::env::var("RMI_QWEN3_TRACE_LAYERS") {
        for part in spec.split(',') {
            if let Ok(layer) = part.trim().parse::<usize>() {
                layers.push(layer);
            }
        }
    }
    layers
}

pub(super) struct Qwen3PrefillScratch {
    max_rows: usize,
    max_n_in: usize,
    pub(super) x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    projection: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    prepared: PreparedRows,
}

/// A prompt-only comparison can miss a decode divergence that changes the
/// sampled answer while every prompt logit remains within tolerance.
/// shortcut: 16 decode steps, request-scoped validation is needed for longer guarantees.
const MODEL_CONTRACT_DECODE_STEPS: usize = 16;

/// The Vulkan arena is sized for the prefill chunk's row count and is
/// mirrored by a staging buffer of the same size, so a bigger batch means a
/// bigger device allocation on top of the uploaded weights. On a shared
/// memory budget that is enough to lose the device, so the GPU caps prefill
/// chunks at 64 rows.
#[cfg(feature = "vulkan")]
pub(super) const VULKAN_MAX_PREFILL_ROWS: usize = 64;

impl Qwen3PrefillScratch {
    pub(super) fn new(max_rows: usize, model: &Qwen3Model) -> Self {
        let config = &model.config;
        let n_q = config.n_head * config.n_embd_head_k;
        let n_k = config.n_head_kv * config.n_embd_head_k;
        let n_v = config.n_head_kv * config.n_embd_head_v;
        let n_attn = config.n_head * config.n_embd_head_v;
        let max_n_in = config.n_embd.max(n_attn).max(config.n_ff);
        Self {
            max_rows,
            max_n_in,
            x: vec![0.0; max_rows * config.n_embd],
            normed: vec![0.0; max_rows * config.n_embd],
            q: vec![0.0; max_rows * n_q],
            k: vec![0.0; max_rows * n_k],
            v: vec![0.0; max_rows * n_v],
            attn: vec![0.0; max_rows * n_attn],
            projection: vec![0.0; max_rows * config.n_embd],
            gate: vec![0.0; max_rows * config.n_ff],
            up: vec![0.0; max_rows * config.n_ff],
            down: vec![0.0; max_rows * config.n_embd],
            prepared: PreparedRows::new(max_rows, max_n_in),
        }
    }

    pub(super) fn reset_for(&mut self, max_rows: usize, model: &Qwen3Model) {
        if self.max_rows != max_rows {
            *self = Self::new(max_rows, model);
        }
    }

    fn bytes(&self) -> usize {
        let f32_values = self.x.len()
            + self.normed.len()
            + self.q.len()
            + self.k.len()
            + self.v.len()
            + self.attn.len()
            + self.projection.len()
            + self.gate.len()
            + self.up.len()
            + self.down.len();
        f32_values * std::mem::size_of::<f32>()
            + self.max_rows * self.max_n_in
            + self.max_rows * self.max_n_in.div_ceil(32) * std::mem::size_of::<f32>()
            + self.max_rows
                * (self.max_n_in / crate::ops::quant::QK_K)
                * std::mem::size_of::<crate::ops::quant::BlockQ8K>()
    }
}

#[derive(Clone, Copy)]
enum KvPtrs {
    F16 { k: *mut u16, v: *mut u16 },
    F32 { k: *mut f32, v: *mut f32 },
}

fn add_deepstack_embedding(
    hidden: &mut [f32],
    deepstack: &[f32],
    layer: usize,
    token: usize,
    token_count: usize,
    width: usize,
) {
    let start = (layer * token_count + token) * width;
    for (value, addition) in hidden.iter_mut().zip(&deepstack[start..start + width]) {
        *value += *addition;
    }
}

fn matmul_rows(
    prepared: &mut PreparedRows,
    prepared_for: &mut Option<(usize, bool, bool)>,
    weight: &Weight<'_>,
    input: &[f32],
    output: &mut [f32],
    rows: usize,
    n_in: usize,
    model: &Qwen3Model,
) -> Result<(), String> {
    if model.uses_weight_only_projections() && weight.ggml_type.type_traits().0 > 1 {
        weight.matmul_weight_only(input, output, &model.pool)?;
        return Ok(());
    }
    let requirements = (n_in, weight.needs_q8_0_activation(), weight.uses_q8_k());
    if *prepared_for != Some(requirements) {
        prepared.prepare(input, rows, n_in, requirements.1, requirements.2)?;
        *prepared_for = Some(requirements);
    }
    prepared.matmul(weight, input, output, &model.pool)
}

impl Qwen3Session<'_> {
    // Embedding-input callers can append known tokens without projecting or copying logits.
    pub(in crate::models) fn prefill(
        &mut self,
        input: &Qwen3Input<'_>,
        batch_size: usize,
        need_logits: bool,
    ) -> Result<Duration, String> {
        let _scope = self.compute_policy.cpu_scope();
        #[cfg(feature = "vulkan")]
        if self.compute_policy == crate::compute::ComputePolicy::Vulkan
            && self.gpu.is_none()
            && self.hidden_linear.is_none()
        {
            return Err("Vulkan session unavailable; create a new session to retry".into());
        }
        let batch_size = checked_prefill_batch_size(Some(batch_size))?;
        if input.token_ids.is_empty() {
            return Err("Qwen3 prompt must contain at least one token".into());
        }
        validate_input_shapes(
            input.token_ids.len(),
            self.model.config.n_embd,
            input.positions.len(),
            input.embeddings.map(<[f32]>::len),
        )?;
        validate_token_ids(input.token_ids, self.model.config.vocab)?;
        if input
            .embeddings
            .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err("Input embeddings contain NaN or infinity".into());
        }
        if let Some(deepstack) = input.deepstack_embeddings {
            let expected = input
                .token_ids
                .len()
                .checked_mul(self.model.config.n_embd)
                .and_then(|values| values.checked_mul(self.model.config.n_deepstack_layers))
                .ok_or_else(|| "Deepstack embedding shape overflow".to_string())?;
            if deepstack.len() != expected || deepstack.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "Invalid deepstack embedding value count: expected {expected}, got {}",
                    deepstack.len()
                ));
            }
        }
        let prefill_base = self.kv_state.seq_len;
        let final_len = prefill_base
            .checked_add(input.token_ids.len())
            .ok_or_else(|| "Qwen3 prompt length overflow".to_string())?;
        if final_len > self.capacity {
            return Err(format!(
                "Qwen3 prompt requires capacity {final_len}; session has {}",
                self.capacity
            ));
        }

        // The parity trace is token-major and includes logits for every prompt row.
        #[cfg(feature = "parity-trace")]
        let trace_each_token = std::env::var_os("RMI_PARITY_TRACE").is_some();
        #[cfg(not(feature = "parity-trace"))]
        let trace_each_token = false;
        #[cfg(feature = "vulkan")]
        let trace_resident_logits = trace_each_token
            && std::env::var("RMI_PARITY_FILTER")
                .is_ok_and(|filter| filter.split(',').any(|name| name == RESIDENT_LOGITS_TRACE));
        #[cfg(not(feature = "vulkan"))]
        let (chunk_size, balance) = (batch_size, false);
        #[cfg(feature = "vulkan")]
        let (chunk_size, balance) = if self.gpu.is_some() {
            let cap = batch_size.min(VULKAN_MAX_PREFILL_ROWS);
            // Balancing a 64-row limit keeps every chunk of a split prompt
            // at 32+ rows. Smaller requested batches keep their grouping.
            (cap, cap == VULKAN_MAX_PREFILL_ROWS)
        } else {
            (batch_size, false)
        };
        let max_rows = chunk_size.min(self.capacity);
        let weight_only = self.model.uses_weight_only_projections();
        if (weight_only
            || self.hidden_linear.is_some()
            || (self.compute_policy == crate::compute::ComputePolicy::Auto
                && crate::models::qwen3::is_wevisone(self.model.source.as_ref())))
            && self
                .hidden_linear
                .as_ref()
                .is_none_or(|linear| linear.max_rows() < max_rows)
        {
            let projection_policy = if weight_only {
                self.hidden_linear.as_ref().map_or(
                    crate::compute::ComputePolicy::Cpu,
                    crate::compute::linear::LinearExecutor::policy,
                )
            } else {
                self.compute_policy
            };
            self.enable_projection_offload(projection_policy, max_rows)?;
        }
        self.prefill_scratch.reset_for(max_rows, self.model);
        #[cfg(feature = "vulkan")]
        let validate_gpu_contract = self.gpu.is_some()
            && !self.gpu_contract_validated
            && self.kv_state.seq_len == 0
            && need_logits;
        let started = Instant::now();
        let t_prefill = Instant::now();
        for range in prefill_chunks_with_balance(input.token_ids.len(), chunk_size, balance) {
            let base = self.kv_state.seq_len;
            let project_last_logits = need_logits && range.end == input.token_ids.len();
            #[cfg(feature = "vulkan")]
            if let Some(gpu) = &mut self.gpu {
                let rows = range.len();
                let width = self.model.config.n_embd;
                for row in 0..rows {
                    let token = range.start + row;
                    let output = &mut self.prefill_scratch.x[row * width..(row + 1) * width];
                    if let Some(embeddings) = input.embeddings {
                        output.copy_from_slice(&embeddings[token * width..(token + 1) * width]);
                    } else {
                        self.model
                            .token_embedding
                            .embedding_lookup(input.token_ids[token], output);
                    }
                }
                let result = (|| -> Result<(), String> {
                    if trace_each_token && !trace_resident_logits {
                        return Err(format!(
                            "Qwen3 Vulkan prefill supports only {RESIDENT_LOGITS_TRACE}; select it explicitly in RMI_PARITY_FILTER"
                        ));
                    }
                    gpu.reserve_rows(self.model, max_rows)
                        .map_err(|error| error.to_string())?;
                    // The cache slot is always `base + row`, but the RoPE
                    // position is not: Qwen3-VL's M-RoPE gives every image
                    // token of a frame the same T value while H and W
                    // advance. Forward the caller's positions verbatim so
                    // the GPU rotates exactly what the CPU rotates.
                    let positions: Vec<[usize; 4]> = input.positions[range.clone()].to_vec();
                    // The DeepStack planes for this chunk, laid out
                    // `[layer][row][n_embd]`.
                    let deepstack = input.deepstack_embeddings.map(|planes| {
                        let layers = self.model.config.n_deepstack_layers;
                        let width = self.model.config.n_embd;
                        let mut chunk = Vec::with_capacity(layers * rows * width);
                        for layer in 0..layers {
                            let start = (layer * input.token_ids.len() + range.start) * width;
                            let end = start + rows * width;
                            chunk.extend_from_slice(&planes[start..end]);
                        }
                        chunk
                    });
                    let t_forward = Instant::now();
                    let result = gpu
                        .forward_chunk(
                            &self.prefill_scratch.x[..rows * width],
                            base,
                            crate::vulkan::dense::ChunkExtras {
                                positions: Some(&positions),
                                deepstack: deepstack.as_deref(),
                            },
                            rows,
                            project_last_logits,
                        )
                        .map_err(|error| error.to_string())?;
                    crate::models::qwen3::trunk::util::add_decode_segment(
                        0,
                        t_forward.elapsed().as_nanos() as u64,
                    );
                    let t_kv = Instant::now();
                    crate::vulkan::qwen3::commit_shadow_kv_chunk(
                        &mut self.kv_state,
                        base,
                        rows,
                        result.k_delta,
                        result.v_delta,
                    )?;
                    crate::models::qwen3::trunk::util::add_decode_segment(
                        1,
                        t_kv.elapsed().as_nanos() as u64,
                    );
                    let t_logits = Instant::now();
                    if project_last_logits {
                        self.scratch.logits.copy_from_slice(result.logits);
                    }
                    gpu.commit_token();
                    crate::models::qwen3::trunk::util::add_decode_segment(
                        2,
                        t_logits.elapsed().as_nanos() as u64,
                    );
                    Ok(())
                })();
                match result {
                    Ok(()) => {
                        self.compute_policy.trace(
                            "resident_decoder",
                            crate::compute::UsedBackend::Vulkan,
                            range.len(),
                        );
                        continue;
                    }
                    Err(error) => {
                        gpu.abort_token();
                        self.gpu = None;
                        self.full_model_gpu_failed = true;
                        if self.compute_policy == crate::compute::ComputePolicy::Vulkan {
                            return Err(error);
                        }
                        eprintln!("[GPU] Qwen3 Vulkan chunk {}..{} failed: {error}. Recomputing this entire input on CPU.", range.start, range.end);
                        return self.replay_prefill_on_cpu(
                            input,
                            batch_size,
                            need_logits,
                            prefill_base,
                            &error,
                        );
                    }
                }
            }
            let project_logits = project_last_logits || (need_logits && trace_each_token);
            if let Err(error) = self
                .forward_cpu_chunk(input, range.clone(), project_logits)
                .and_then(|()| self.validate_cpu_chunk(base, range.len(), project_logits))
            {
                self.kv_state.seq_len = base;
                return Err(error);
            }
            self.kv_state.seq_len = base + range.len();
            self.compute_policy
                .trace("decoder", crate::compute::UsedBackend::Cpu, range.len());
            self.kv_state.update_access();
        }
        crate::models::qwen3::trunk::util::add_decode_segment(
            3,
            t_prefill.elapsed().as_nanos() as u64,
        );
        #[cfg(feature = "vulkan")]
        if validate_gpu_contract && self.gpu.is_some() {
            // The opt-in contract runs a separate CPU prefill and decode probe.
            if std::env::var("RMI_MODEL_CONTRACT").is_ok() {
                if let Err(error) = self.validate_gpu_prefill(input, batch_size) {
                    if self.compute_policy == crate::compute::ComputePolicy::Vulkan {
                        let Some(gpu) = &mut self.gpu else {
                            return Err(format!("Qwen3 Vulkan model contract failed: {error}"));
                        };
                        // A failed decode probe can leave its tokens in the live session.
                        if self.kv_state.seq_len != final_len {
                            gpu.reset();
                            self.kv_state.reset();
                            self.gpu_contract_validated = true;
                            self.prefill(input, batch_size, need_logits)?;
                        }
                        eprintln!(
                            "[GPU] Qwen3 Vulkan model contract failed: {error}. \
                             Continuing on the GPU because the Vulkan backend was requested \
                             explicitly."
                        );
                    } else {
                        eprintln!(
                            "[GPU] Qwen3 Vulkan model contract failed: {error}. \
                             Falling back to CPU."
                        );
                        self.gpu = None;
                        self.full_model_gpu_failed = true;
                        return self.replay_prefill_on_cpu(
                            input,
                            batch_size,
                            need_logits,
                            prefill_base,
                            &error,
                        );
                    }
                }
            }
            self.gpu_contract_validated = true;
        }
        let elapsed = started.elapsed();
        Ok(elapsed)
    }

    #[cfg(any(test, feature = "vulkan"))]
    fn replay_prefill_on_cpu(
        &mut self,
        input: &Qwen3Input<'_>,
        batch_size: usize,
        need_logits: bool,
        prefill_base: usize,
        gpu_error: &str,
    ) -> Result<Duration, String> {
        // Earlier device chunks from this call have not passed the model contract.
        self.kv_state.seq_len = prefill_base;
        self.prefill(input, batch_size, need_logits)
            .map_err(|error| format!("{error}; original Vulkan error: {gpu_error}"))
    }

    #[cfg(feature = "vulkan")]
    fn validate_gpu_prefill(
        &mut self,
        input: &Qwen3Input<'_>,
        batch_size: usize,
    ) -> Result<(), String> {
        let mut cpu = Qwen3Session::new_with_compute(
            self.model,
            self.capacity,
            // The reference must keep the session's own cache format: the
            // resident decoder writes F32 into an F32 cache and F16-rounded
            // values into an F16 one, and `validate_model_kv` compares the
            // two caches element by element.
            self.kv_state.format,
            KvLifecycle::Ephemeral,
            crate::compute::ComputePolicy::Cpu,
        )?;
        cpu.prefill(input, batch_size, true)?;
        validate_model_logits(&self.scratch.logits, &cpu.scratch.logits)?;
        validate_model_kv(&self.kv_state, &cpu.kv_state)?;

        let decode_steps = self
            .capacity
            .saturating_sub(input.token_ids.len())
            .min(MODEL_CONTRACT_DECODE_STEPS);
        if decode_steps == 0 {
            return Ok(());
        }

        let mut gpu_logits = self.scratch.logits.clone();
        for step in 0..decode_steps {
            let gpu_token = greedy_token(&gpu_logits)?;
            let cpu_token = greedy_token(&cpu.scratch.logits)?;
            if gpu_token != cpu_token {
                return Err(format!(
                    "model decode token mismatch at step {step}: gpu={gpu_token} cpu={cpu_token}"
                ));
            }

            let token_ids = [cpu_token];
            let positions = [checked_generated_position(input.positions, step)?];
            let decode_input = Qwen3Input {
                token_ids: &token_ids,
                positions: &positions,
                embeddings: None,
                deepstack_embeddings: None,
            };
            let base = cpu.kv_state.seq_len;
            cpu.prefill(&decode_input, 1, true)?;

            // Reuse the resident GPU session for the probe. The outer
            // admission call restores the original prompt state on success.
            self.gpu_contract_validated = true;
            let gpu_result = self.prefill(&decode_input, 1, true);
            self.gpu_contract_validated = false;
            gpu_result?;
            if self.gpu.is_none() {
                return Err("GPU decode contract probe disabled the Vulkan session".into());
            }
            validate_model_logits(&self.scratch.logits, &cpu.scratch.logits)?;
            validate_model_kv_range(&self.kv_state, &cpu.kv_state, base, 1)?;
            gpu_logits.clone_from(&self.scratch.logits);
        }

        // The probe advanced the live GPU/CPU state. Rebuild the resident GPU
        // state so the caller can continue from the original prompt exactly.
        if let Some(gpu) = &mut self.gpu {
            gpu.reset();
        }
        self.kv_state.reset();
        self.gpu_contract_validated = true;
        let replay = self.prefill(input, batch_size, true);
        self.gpu_contract_validated = false;
        replay?;
        if self.gpu.is_none() {
            return Err("GPU prompt replay disabled the Vulkan session".into());
        }
        Ok(())
    }

    fn validate_cpu_chunk(
        &self,
        base: usize,
        rows: usize,
        project_logits: bool,
    ) -> Result<(), String> {
        let config = &self.model.config;
        if self.prefill_scratch.x[..rows * config.n_embd]
            .iter()
            .any(|value| !value.is_finite())
            || (project_logits && self.scratch.logits.iter().any(|value| !value.is_finite()))
        {
            return Err("Qwen3 prefill produced non-finite output".into());
        }
        let stride = config.n_head_kv * config.n_embd_head_k.max(config.n_embd_head_v);
        for layer in 0..config.n_layer {
            let start = (layer * self.capacity + base) * stride;
            let end = start + rows * stride;
            let finite = match &self.kv_state.cache {
                KvCache::F16(cache) => cache.k[start..end]
                    .iter()
                    .chain(&cache.v[start..end])
                    .all(|word| word & 0x7c00 != 0x7c00),
                KvCache::F32(cache) => cache.k[start..end]
                    .iter()
                    .chain(&cache.v[start..end])
                    .all(|value| value.is_finite()),
            };
            if !finite {
                return Err(format!(
                    "Qwen3 prefill produced non-finite KV in layer {layer}"
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn forward_cpu_chunk(
        &mut self,
        input: &Qwen3Input<'_>,
        range: Range<usize>,
        project_logits: bool,
    ) -> Result<(), String> {
        if range.is_empty() || range.end > input.token_ids.len() {
            return Err("Invalid Qwen3 CPU prefill range".into());
        }
        let rows = range.len();
        #[cfg(feature = "parity-trace")]
        let _trace = parity_trace::TokenMajorTrace::new(rows);
        #[cfg(feature = "parity-trace")]
        let trace_layers = trace_layers();
        if rows > self.prefill_scratch.max_rows {
            return Err(format!(
                "Qwen3 prefill rows {rows} exceed scratch capacity {}",
                self.prefill_scratch.max_rows
            ));
        }
        let model = self.model;
        let config = &model.config;
        let capacity = self.capacity;
        let base_position = self.kv_state.seq_len;
        if base_position + rows > capacity {
            return Err("Qwen3 CPU prefill chunk exceeds session capacity".into());
        }
        let n_q = checked_product("query width", config.n_head, config.n_embd_head_k)?;
        let n_k = checked_product("key width", config.n_head_kv, config.n_embd_head_k)?;
        let n_v = checked_product("value width", config.n_head_kv, config.n_embd_head_v)?;
        let n_attn = checked_product(
            "attention output width",
            config.n_head,
            config.n_embd_head_v,
        )?;
        let kv_stride = n_k.max(n_v);
        let kv_cache_size = checked_product(
            "KV cache values",
            checked_product("KV cache rows", config.n_layer, capacity)?,
            kv_stride,
        )?;
        let blockwise = self.blockwise_k;
        self.prefill_scratch.prepared.blockwise_k = blockwise;
        let softmax = if blockwise {
            softmax_ggml_inplace
        } else {
            softmax_inplace
        };
        let kv_dot = if blockwise { dot_f16_kv } else { dot_f16 };
        let group_size = config.n_head / config.n_head_kv;
        let kq_scale = 1.0 / (config.n_embd_head_k as f32).sqrt();
        let kv_ptrs = match &mut self.kv_state.cache {
            KvCache::F16(cache) => KvPtrs::F16 {
                k: cache.k.as_mut_ptr(),
                v: cache.v.as_mut_ptr(),
            },
            KvCache::F32(cache) => KvPtrs::F32 {
                k: cache.k.as_mut_ptr(),
                v: cache.v.as_mut_ptr(),
            },
        };

        let x = &mut self.prefill_scratch.x[..rows * config.n_embd];
        for row in 0..rows {
            let token = range.start + row;
            let output = &mut x[row * config.n_embd..(row + 1) * config.n_embd];
            if let Some(embeddings) = input.embeddings {
                output.copy_from_slice(
                    &embeddings[token * config.n_embd..(token + 1) * config.n_embd],
                );
            } else {
                model
                    .token_embedding
                    .embedding_lookup(input.token_ids[token], output);
            }
            #[cfg(feature = "parity-trace")]
            parity_trace::report(parity_trace::checkpoint_row(
                row,
                "model.input_embed",
                None,
                &[1, config.n_embd],
                output,
            ));
        }

        #[cfg(feature = "vulkan")]
        let _gpu_matmul_scope = self
            .hidden_linear
            .is_none()
            .then(crate::core::thread_pool::ComputePool::disable_gpu_matmul_for_scope);

        for layer in 0..config.n_layer {
            let weights = &model.layers[layer];
            crate::compute::dense::run_dense_layer(
                &mut |_: usize, op| -> Result<(), String> {
                    use crate::compute::dense::{DenseCpu, DenseNorm, DenseOp, DenseTensor};
                    let final_residual = op
                        == DenseOp::Add {
                            input: DenseTensor::Down,
                            output: DenseTensor::X,
                        };
                    if final_residual {
                        #[cfg(feature = "parity-trace")]
                        if trace_layers.contains(&layer) {
                            for row in 0..rows {
                                parity_trace::report(parity_trace::checkpoint_row(
                                    row,
                                    &format!("ffn_out-{layer}"),
                                    Some(layer),
                                    &[1, config.n_embd],
                                    &self.prefill_scratch.down
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                ));
                            }
                        }
                    }
                    // The attention half has no comparable checkpoint of its
                    // own: `kqv_out` is interleaved per head here and flat in
                    // llama.cpp, so the two cannot be compared value by value.
                    // The output projection is `[n_embd]` on both sides, which
                    // makes it the checkpoint that says whether a divergence
                    // found at the next layer's `attn_norm` came from the
                    // attention path or from the FFN path.
                    let attention_residual = op
                        == DenseOp::Add {
                            input: DenseTensor::Projection,
                            output: DenseTensor::X,
                        };
                    if attention_residual {
                        #[cfg(feature = "parity-trace")]
                        if trace_layers.contains(&layer) {
                            for row in 0..rows {
                                parity_trace::report(parity_trace::checkpoint_row(
                                    row,
                                    &format!("attn_proj-{layer}"),
                                    Some(layer),
                                    &[1, config.n_embd],
                                    &self.prefill_scratch.projection
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                ));
                            }
                        }
                    }
                    match op {
                        DenseOp::QkNormRope => {
                            for row in 0..rows {
                                let token = range.start + row;
                                let position = input.positions[token];
                                let q = &mut self.prefill_scratch.q[row * n_q..(row + 1) * n_q];
                                let k = &mut self.prefill_scratch.k[row * n_k..(row + 1) * n_k];
                                let v = &mut self.prefill_scratch.v[row * n_v..(row + 1) * n_v];
                                if let Some(bias) = weights.q_bias.as_deref() {
                                    for (value, bias) in q.iter_mut().zip(bias) {
                                        *value += *bias;
                                    }
                                }
                                if let Some(bias) = weights.k_bias.as_deref() {
                                    for (value, bias) in k.iter_mut().zip(bias) {
                                        *value += *bias;
                                    }
                                }
                                if let Some(bias) = weights.v_bias.as_deref() {
                                    for (value, bias) in v.iter_mut().zip(bias) {
                                        *value += *bias;
                                    }
                                }
                                #[cfg(feature = "parity-trace")]
                                if trace_layers.contains(&layer) {
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Qcur_raw-{layer}"),
                                        Some(layer),
                                        &[config.n_head, config.n_embd_head_k],
                                        q,
                                    ));
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Kcur_raw-{layer}"),
                                        Some(layer),
                                        &[config.n_head_kv, config.n_embd_head_k],
                                        k,
                                    ));
                                }
                                if let (Some(q_norm), Some(k_norm)) =
                                    (weights.q_norm.as_deref(), weights.k_norm.as_deref())
                                {
                                    for head in q.chunks_exact_mut(config.n_embd_head_k) {
                                        rms_norm_inplace(head, q_norm, config.eps);
                                    }
                                    for head in k.chunks_exact_mut(config.n_embd_head_k) {
                                        rms_norm_inplace(head, k_norm, config.eps);
                                    }
                                }
                                #[cfg(feature = "parity-trace")]
                                if trace_layers.contains(&layer) {
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Qcur_normed-{layer}"),
                                        Some(layer),
                                        &[config.n_head, config.n_embd_head_k],
                                        q,
                                    ));
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Kcur_normed-{layer}"),
                                        Some(layer),
                                        &[config.n_head_kv, config.n_embd_head_k],
                                        k,
                                    ));
                                }
                                for head in q.chunks_exact_mut(config.n_embd_head_k) {
                                    match config.rope {
                                        Qwen3Rope::Neox => rope_neox_inplace(
                                            head,
                                            position[0],
                                            config.n_embd_head_k,
                                            config.freq_base,
                                        ),
                                        Qwen3Rope::Mrope { sections } => rope_mrope(
                                            head,
                                            position,
                                            sections,
                                            config.n_embd_head_k,
                                            config.freq_base,
                                        ),
                                        Qwen3Rope::Interleaved { sections, n_dims } => {
                                            rope_mrope_interleaved(
                                                head,
                                                position,
                                                sections,
                                                config.n_embd_head_k,
                                                config.freq_base,
                                                n_dims,
                                            )
                                        }
                                    }
                                }
                                for head in k.chunks_exact_mut(config.n_embd_head_k) {
                                    match config.rope {
                                        Qwen3Rope::Neox => rope_neox_inplace(
                                            head,
                                            position[0],
                                            config.n_embd_head_k,
                                            config.freq_base,
                                        ),
                                        Qwen3Rope::Mrope { sections } => rope_mrope(
                                            head,
                                            position,
                                            sections,
                                            config.n_embd_head_k,
                                            config.freq_base,
                                        ),
                                        Qwen3Rope::Interleaved { sections, n_dims } => {
                                            rope_mrope_interleaved(
                                                head,
                                                position,
                                                sections,
                                                config.n_embd_head_k,
                                                config.freq_base,
                                                n_dims,
                                            )
                                        }
                                    }
                                }
                                #[cfg(feature = "parity-trace")]
                                if trace_layers.contains(&layer) {
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Qcur-{layer}"),
                                        Some(layer),
                                        &[config.n_head, config.n_embd_head_k],
                                        q,
                                    ));
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("Kcur-{layer}"),
                                        Some(layer),
                                        &[config.n_head_kv, config.n_embd_head_k],
                                        k,
                                    ));
                                }
                            }
                        }
                        DenseOp::AppendKv => {
                            for row in 0..rows {
                                let k = &self.prefill_scratch.k[row * n_k..(row + 1) * n_k];
                                let v = &self.prefill_scratch.v[row * n_v..(row + 1) * n_v];
                                let physical_row = base_position + row;
                                let layer_base = layer * capacity * kv_stride;
                                match kv_ptrs {
                                    KvPtrs::F16 { k: k_ptr, v: v_ptr } => {
                                        let k_cache = unsafe {
                                            std::slice::from_raw_parts_mut(k_ptr, kv_cache_size)
                                        };
                                        let v_cache = unsafe {
                                            std::slice::from_raw_parts_mut(v_ptr, kv_cache_size)
                                        };
                                        for head in 0..config.n_head_kv {
                                            let k_offset = head * config.n_embd_head_k;
                                            let v_offset = head * config.n_embd_head_v;
                                            let cache_row = layer_base + physical_row * kv_stride;
                                            f32_slice_to_f16(
                                                &k[k_offset..k_offset + config.n_embd_head_k],
                                                &mut k_cache[cache_row + k_offset
                                                    ..cache_row + k_offset + config.n_embd_head_k],
                                            );
                                            f32_slice_to_f16(
                                                &v[v_offset..v_offset + config.n_embd_head_v],
                                                &mut v_cache[cache_row + v_offset
                                                    ..cache_row + v_offset + config.n_embd_head_v],
                                            );
                                        }
                                    }
                                    KvPtrs::F32 { k: k_ptr, v: v_ptr } => {
                                        let k_cache = unsafe {
                                            std::slice::from_raw_parts_mut(k_ptr, kv_cache_size)
                                        };
                                        let v_cache = unsafe {
                                            std::slice::from_raw_parts_mut(v_ptr, kv_cache_size)
                                        };
                                        for head in 0..config.n_head_kv {
                                            let k_offset = head * config.n_embd_head_k;
                                            let v_offset = head * config.n_embd_head_v;
                                            let cache_row = layer_base + physical_row * kv_stride;
                                            k_cache[cache_row + k_offset
                                                ..cache_row + k_offset + config.n_embd_head_k]
                                                .copy_from_slice(
                                                    &k[k_offset..k_offset + config.n_embd_head_k],
                                                );
                                            v_cache[cache_row + v_offset
                                                ..cache_row + v_offset + config.n_embd_head_v]
                                                .copy_from_slice(
                                                    &v[v_offset..v_offset + config.n_embd_head_v],
                                                );
                                        }
                                    }
                                }
                            }
                        }
                        DenseOp::Attention => {
                            let q_ptr = self.prefill_scratch.q.as_ptr();
                            let attn_ptr = self.prefill_scratch.attn.as_mut_ptr();
                            let scores_ptr = self.scratch.scores.as_mut_ptr();
                            let score_stride = self.scratch.score_stride;
                            model.pool.compute(move |thread, threads| {
                                let scores = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        scores_ptr.add(thread * score_stride),
                                        score_stride,
                                    )
                                };
                                let mut column = Vec::new();
                                let f16_scratch = scores.as_mut_ptr().cast::<u16>();
                                let head_start = thread * config.n_head / threads;
                                let head_end = (thread + 1) * config.n_head / threads;
                                let layer_base = layer * capacity * kv_stride;
                                for row in 0..rows {
                                    let physical_row = base_position + row;
                                    let visible = physical_row + 1;
                                    let n_padded = visible.div_ceil(256) * 256;
                                    let q = unsafe {
                                        std::slice::from_raw_parts(q_ptr.add(row * n_q), n_q)
                                    };
                                    let attn = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            attn_ptr.add(row * n_attn),
                                            n_attn,
                                        )
                                    };
                                    match kv_ptrs {
                                        KvPtrs::F16 { k: k_ptr, v: v_ptr } => {
                                            let k_cache = unsafe {
                                                std::slice::from_raw_parts(k_ptr, kv_cache_size)
                                            };
                                            let v_cache = unsafe {
                                                std::slice::from_raw_parts(v_ptr, kv_cache_size)
                                            };
                                            for head in head_start..head_end {
                                                let kv_head = head / group_size;
                                                let q_offset = head * config.n_embd_head_k;
                                                let output_offset = head * config.n_embd_head_v;
                                                let output = &mut attn[output_offset
                                                    ..output_offset + config.n_embd_head_v];
                                                let query = unsafe {
                                                    std::slice::from_raw_parts_mut(
                                                        output.as_mut_ptr().cast::<u16>(),
                                                        config.n_embd_head_k,
                                                    )
                                                };
                                                f32_slice_to_f16(
                                                    &q[q_offset..q_offset + config.n_embd_head_k],
                                                    query,
                                                );
                                                scores[..n_padded].fill(f32::NEG_INFINITY);
                                                for token in 0..visible {
                                                    let cache_row = layer_base + token * kv_stride;
                                                    let key_offset =
                                                        cache_row + kv_head * config.n_embd_head_k;
                                                    scores[token] = kv_dot(
                                                        query,
                                                        &k_cache[key_offset
                                                            ..key_offset + config.n_embd_head_k],
                                                        config.n_embd_head_k,
                                                    ) * kq_scale;
                                                }
                                                softmax(&mut scores[..n_padded]);
                                                for index in 0..n_padded {
                                                    unsafe {
                                                        *f16_scratch.add(index) =
                                                            f32_to_f16(scores[index]);
                                                    }
                                                }
                                                let weights = unsafe {
                                                    std::slice::from_raw_parts(
                                                        f16_scratch,
                                                        n_padded,
                                                    )
                                                };
                                                let values = unsafe {
                                                    std::slice::from_raw_parts_mut(
                                                        f16_scratch.add(score_stride),
                                                        n_padded,
                                                    )
                                                };
                                                values[visible..].fill(0);
                                                for dimension in 0..config.n_embd_head_v {
                                                    for token in 0..visible {
                                                        let cache_row =
                                                            layer_base + token * kv_stride;
                                                        values[token] = v_cache[cache_row
                                                            + kv_head * config.n_embd_head_v
                                                            + dimension];
                                                    }
                                                    output[dimension] =
                                                        kv_dot(values, weights, n_padded);
                                                }
                                            }
                                        }
                                        KvPtrs::F32 { k: k_ptr, v: v_ptr } => {
                                            let k_cache = unsafe {
                                                std::slice::from_raw_parts(k_ptr, kv_cache_size)
                                            };
                                            let v_cache = unsafe {
                                                std::slice::from_raw_parts(v_ptr, kv_cache_size)
                                            };
                                            for head in head_start..head_end {
                                                let kv_head = head / group_size;
                                                let q_offset = head * config.n_embd_head_k;
                                                let output_offset = head * config.n_embd_head_v;
                                                let output = &mut attn[output_offset
                                                    ..output_offset + config.n_embd_head_v];
                                                let query =
                                                    &q[q_offset..q_offset + config.n_embd_head_k];
                                                scores[..n_padded].fill(f32::NEG_INFINITY);
                                                for token in 0..visible {
                                                    let cache_row = layer_base + token * kv_stride;
                                                    let key_offset =
                                                        cache_row + kv_head * config.n_embd_head_k;
                                                    scores[token] = dot_f32(
                                                        query,
                                                        &k_cache[key_offset
                                                            ..key_offset + config.n_embd_head_k],
                                                        config.n_embd_head_k,
                                                    ) * kq_scale;
                                                }
                                                softmax(&mut scores[..n_padded]);
                                                let weights = &scores[..n_padded];
                                                if blockwise {
                                                    // Use the same vector reduction as QK with a zero-padded V column.
                                                    column.resize(n_padded, 0.0);
                                                    for (dimension, out) in
                                                        output.iter_mut().enumerate()
                                                    {
                                                        for (token, value) in
                                                            column[..visible].iter_mut().enumerate()
                                                        {
                                                            *value = v_cache[layer_base
                                                                + token * kv_stride
                                                                + kv_head * config.n_embd_head_v
                                                                + dimension];
                                                        }
                                                        *out = dot_f32(&column, weights, n_padded);
                                                    }
                                                    continue;
                                                }
                                                for dimension in 0..config.n_embd_head_v {
                                                    let mut value = 0.0;
                                                    let mut exact = 0.0f64;
                                                    for token in 0..visible {
                                                        let cache_row =
                                                            layer_base + token * kv_stride;
                                                        let product = weights[token]
                                                            * v_cache[cache_row
                                                                + kv_head * config.n_embd_head_v
                                                                + dimension];
                                                        if scalar_mode() {
                                                            exact += f64::from(product);
                                                        } else {
                                                            value += product;
                                                        }
                                                    }
                                                    output[dimension] = if scalar_mode() {
                                                        exact as f32
                                                    } else {
                                                        value
                                                    };
                                                }
                                            }
                                        }
                                    }
                                }
                            });

                            #[cfg(feature = "parity-trace")]
                            if trace_layers.contains(&layer) {
                                for row in 0..rows {
                                    parity_trace::report(parity_trace::checkpoint_row(
                                        row,
                                        &format!("kqv_out-{layer}"),
                                        Some(layer),
                                        &[config.n_head, config.n_embd_head_v],
                                        &self.prefill_scratch.attn
                                            [row * n_attn..(row + 1) * n_attn],
                                    ));
                                }
                            }
                        }
                        DenseOp::Moe {
                            input: DenseTensor::Normed,
                            output: DenseTensor::Down,
                        } => {
                            let mut experts = if self.hidden_linear.is_some()
                                && self.compute_policy == crate::compute::ComputePolicy::Vulkan
                            {
                                use crate::compute::linear::{LinearBinding, LinearExecutor};
                                let bindings =
                                    [&weights.moe_gate, &weights.moe_up, &weights.moe_down]
                                        .into_iter()
                                        .flatten()
                                        .flatten()
                                        .map(LinearBinding::forward_projection)
                                        .collect();
                                Some(
                                    LinearExecutor::new(
                                        self.compute_policy,
                                        bindings,
                                        1,
                                        model.pool.clone(),
                                    )
                                    .map_err(|error| error.to_string())?,
                                )
                            } else {
                                None
                            };
                            for row in 0..rows {
                                forward_moe_token(
                                    &self.prefill_scratch.normed
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                    weights,
                                    config,
                                    &mut self.prefill_scratch.down
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                    experts.as_mut(),
                                )?;
                            }
                        }
                        op => DenseCpu {
                            buffers: [
                                &mut self.prefill_scratch.x[..rows * config.n_embd],
                                &mut self.prefill_scratch.normed[..rows * config.n_embd],
                                &mut self.prefill_scratch.q[..rows * n_q],
                                &mut self.prefill_scratch.k[..rows * n_k],
                                &mut self.prefill_scratch.v[..rows * n_v],
                                &mut self.prefill_scratch.attn[..rows * n_attn],
                                &mut self.prefill_scratch.projection[..rows * config.n_embd],
                                // Historical scratch names are reversed relative to the weight roles.
                                &mut self.prefill_scratch.up[..rows * config.n_ff],
                                &mut self.prefill_scratch.gate[..rows * config.n_ff],
                                &mut self.prefill_scratch.down[..rows * config.n_embd],
                            ],
                            matrices: [
                                &weights.wq,
                                &weights.wk,
                                &weights.wv,
                                &weights.wo,
                                &weights.w_gate,
                                &weights.w_up,
                                &weights.w_down,
                            ],
                            norms: [&weights.attn_norm, &weights.ffn_norm],
                            prepared: &mut self.prefill_scratch.prepared,
                            pool: &model.pool,
                            rows,
                            eps: config.eps,
                            approximate_silu: true,
                        }
                        .execute_with_linear(op, self.hidden_linear.as_mut())?,
                    }
                    if matches!(
                        op,
                        DenseOp::RmsNorm {
                            weight: DenseNorm::Attn,
                            ..
                        }
                    ) {
                        #[cfg(feature = "parity-trace")]
                        if trace_layers.contains(&layer) {
                            for row in 0..rows {
                                parity_trace::report(parity_trace::checkpoint_row(
                                    row,
                                    &format!("attn_norm-{layer}"),
                                    Some(layer),
                                    &[1, config.n_embd],
                                    &self.prefill_scratch.normed
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                ));
                            }
                        }
                    }
                    if final_residual {
                        for row in 0..rows {
                            let start = row * config.n_embd;
                            let end = start + config.n_embd;
                            if layer < config.n_deepstack_layers {
                                if let Some(deepstack) = input.deepstack_embeddings {
                                    add_deepstack_embedding(
                                        &mut self.prefill_scratch.x[start..end],
                                        deepstack,
                                        layer,
                                        range.start + row,
                                        input.token_ids.len(),
                                        config.n_embd,
                                    );
                                }
                            }
                        }

                        #[cfg(feature = "parity-trace")]
                        if !project_logits {
                            for row in 0..rows {
                                parity_trace::report(parity_trace::checkpoint_row(
                                    row,
                                    &format!("hidden_sequence.layer.{layer}"),
                                    Some(layer),
                                    &[1, config.n_embd],
                                    &self.prefill_scratch.x
                                        [row * config.n_embd..(row + 1) * config.n_embd],
                                ));
                            }
                        }
                        #[cfg(test)]
                        if self.fail_cpu_prefill_after_layer == Some(layer) {
                            self.fail_cpu_prefill_after_layer = None;
                            return Err(format!(
                                "injected Qwen3 CPU prefill failure after layer {layer}"
                            )
                            .into());
                        }
                    }
                    Ok(())
                },
                layer,
                weights.moe_router.is_some(),
            )
            .map_err(|error| error.to_string())?;
        }

        #[cfg(feature = "parity-trace")]
        let trace_all = std::env::var_os("RMI_PARITY_TRACE").is_some();
        #[cfg(not(feature = "parity-trace"))]
        let trace_all = false;
        if project_logits {
            for row in if trace_all { 0..rows } else { rows - 1..rows } {
                let last = row * config.n_embd;
                self.scratch
                    .x
                    .copy_from_slice(&self.prefill_scratch.x[last..last + config.n_embd]);
                rms_norm(
                    &self.scratch.x,
                    &model.output_norm,
                    &mut self.scratch.normed,
                    config.eps,
                );
                #[cfg(feature = "parity-trace")]
                parity_trace::report(parity_trace::checkpoint_row(
                    row,
                    "result_norm",
                    None,
                    &[1, config.n_embd],
                    &self.scratch.normed,
                ));
                let mut prepared_for = None;
                matmul_rows(
                    &mut self.prefill_scratch.prepared,
                    &mut prepared_for,
                    &model.output,
                    &self.scratch.normed,
                    &mut self.scratch.logits,
                    1,
                    config.n_embd,
                    model,
                )?;
                #[cfg(feature = "parity-trace")]
                parity_trace::report(parity_trace::checkpoint_row(
                    row,
                    "result_output",
                    None,
                    &[config.vocab],
                    &self.scratch.logits,
                ));
            }
        }
        Ok(())
    }

    pub fn scratch_bytes(&self) -> usize {
        let scratch = &self.scratch;
        let f32_values = scratch.x.len()
            + scratch.normed.len()
            + scratch.q.len()
            + scratch.k_new.len()
            + scratch.v_new.len()
            + scratch.attn_out.len()
            + scratch.attn_proj.len()
            + scratch.down_buf.len()
            + scratch.gate_buf.len()
            + scratch.up_buf.len()
            + scratch.logits.len()
            + scratch.scale_buf.len()
            + scratch.scores.len();
        self.prefill_scratch.bytes()
            + f32_values * std::mem::size_of::<f32>()
            + scratch.q8_buf.len()
            + scratch.q8k_buf.len() * std::mem::size_of::<crate::ops::quant::BlockQ8K>()
    }

    #[cfg(test)]
    pub(super) fn fail_cpu_prefill_after_layer_for_test(&mut self, layer: usize) {
        self.fail_cpu_prefill_after_layer = Some(layer);
    }
}

#[cfg(test)]
mod tests {
    use super::add_deepstack_embedding;

    #[test]
    fn deepstack_injection_uses_layer_major_token_rows() {
        let deepstack = [
            1.0, 2.0, 3.0, 4.0, // decoder layer 0, prompt tokens 0 and 1
            5.0, 6.0, 7.0, 8.0, // decoder layer 1, prompt tokens 0 and 1
        ];
        let mut hidden = [10.0, 20.0];
        add_deepstack_embedding(&mut hidden, &deepstack, 1, 0, 2, 2);
        assert_eq!(hidden, [15.0, 26.0]);
    }

    #[test]
    fn cpu_prefill_replay_discards_partial_device_kv_and_preserves_committed_prefix() {
        use crate::compute::ComputePolicy;
        use crate::core::scratchpad::KvCache;
        use crate::models::qwen3::trunk::{Qwen3Input, Qwen3Session};

        let _scope = ComputePolicy::Cpu.enter_legacy_scope();
        let model = super::super::tests::deterministic_session_model(16);
        for prefix in [0, 2] {
            let session = || {
                Qwen3Session::new_with_kv_state(
                    &model,
                    16,
                    crate::core::scratchpad::KvFormat::F32,
                    crate::core::scratchpad::KvLifecycle::Ephemeral,
                )
                .unwrap()
            };
            let mut expected = session();
            let mut replay = session();
            let tokens = [0, 1, 2, 3, 4, 5];
            let positions: Vec<_> = (0..tokens.len()).map(|i| [i, 0, 0, 0]).collect();
            let request = |start, end| Qwen3Input {
                token_ids: &tokens[start..end],
                positions: &positions[start..end],
                embeddings: None,
                deepstack_embeddings: None,
            };
            if prefix != 0 {
                for session in [&mut expected, &mut replay] {
                    session.prefill(&request(0, prefix), 2, true).unwrap();
                }
            }
            expected.prefill(&request(prefix, 6), 2, true).unwrap();
            replay
                .prefill(&request(prefix, prefix + 2), 2, true)
                .unwrap();
            if let KvCache::F32(cache) = &mut replay.kv_state.cache {
                cache.k[prefix * 32] = f32::NAN;
                cache.v[prefix * 32] = f32::NAN;
            } else {
                panic!("fixture must have F32 KV");
            }
            replay
                .replay_prefill_on_cpu(&request(prefix, 6), 2, true, prefix, "injected device loss")
                .unwrap();
            assert_eq!(replay.kv_state.seq_len, 6);
            assert_eq!(replay.last_logits(), expected.last_logits());
            match (&replay.kv_state.cache, &expected.kv_state.cache) {
                (KvCache::F32(actual), KvCache::F32(expected)) => {
                    assert_eq!(actual.k, expected.k);
                    assert_eq!(actual.v, expected.v);
                }
                _ => unreachable!(),
            }
            replay.fail_cpu_prefill_after_layer_for_test(0);
            let error = replay
                .replay_prefill_on_cpu(&request(prefix, 6), 2, true, prefix, "injected device loss")
                .unwrap_err();
            assert!(error.contains("original Vulkan error: injected device loss"));
            assert_eq!(replay.kv_state.seq_len, prefix);
        }
    }
}
