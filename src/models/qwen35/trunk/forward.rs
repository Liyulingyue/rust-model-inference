//! Forward-pass implementations for the shared hybrid trunk.
//!
//! Layer dispatch:
//!   `forward` → `forward_dense_attn_layer` (attention) | `forward_recurrent_layer` (Mamba SSM)
//!             → `forward_ffn_parallel` (shared SwiGLU FFN)
//!
//! The dense and recurrent paths are mutually exclusive per layer
//! (selected by `config.is_recurrent`). Both produce a `[n_tokens, n_embd]`
//! post-attention tensor that the outer `forward` loop post-norms and feeds
//! to FFN.

use super::config::Qwen35Config;
use super::scratch::{kv_cache_pos, kv_cache_store};
use super::util::{gdn_l2_norm, softplus_f32};
use super::weights::{Qwen35LayerWeights, Qwen35Model};
use crate::app::cli::KvFormat;
use crate::core::scratchpad::KvCache;
use crate::core::tensor::TensorSource;
use crate::core::thread_pool::ComputePool;
use crate::models::edge0::forward::{forward_edge0_moe_token, normalize_recurrent_qk};
use crate::models::edge0::weights::Edge0MoeWeights;
use crate::ops::{
    dot_f32, rope_mrope, rope_mrope_interleaved, rope_neox_inplace, sigmoid_inplace,
    silu_approx_inplace, silu_inplace, silu_mul_approx_inplace, silu_mul_inplace, softmax_inplace,
};
#[cfg(feature = "parity-trace")]
use crate::parity_trace;
#[cfg(feature = "vulkan")]
use crate::vulkan::qwen35::Qwen35VulkanSession;

#[cfg(test)]
thread_local! {
    static CPU_SCAN_FAILURE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// What a recurrent layer does with the rows it is given.
#[derive(Clone, Copy)]
pub(crate) enum RecurrentInput<'a> {
    /// Project the rows into the layer's q/k/v, gate, beta and alpha.
    Project(&'a [f32]),
    /// Reuse the projections a previous pass already computed: the rows are
    /// already in the scratch buffers, and the layer only advances its
    /// state over them.
    ///
    /// This is the speculative rollback's path: it repeats the state
    /// update of the rows the target committed, without projecting them
    /// again and without projecting the layer's output.
    Reuse,
}

#[cfg(test)]
pub(super) fn set_cpu_scan_failure(row: Option<usize>) {
    CPU_SCAN_FAILURE.set(row);
}

impl<'a> super::weights::HybridTrunk<'a> {
    pub fn forward(
        &mut self,
        n_tokens: usize,
        kv_cache: &mut KvCache,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(
            n_tokens,
            None,
            kv_cache,
            scratch,
            pool,
            mrope_positions,
            None,
        )
    }

    pub(crate) fn forward_at(
        &mut self,
        n_tokens: usize,
        base_position: usize,
        kv_cache: &mut KvCache,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(
            n_tokens,
            Some(base_position),
            kv_cache,
            scratch,
            pool,
            mrope_positions,
            None,
        )
    }

    pub(crate) fn forward_impl(
        &mut self,
        n_tokens: usize,
        base_position: Option<usize>,
        kv_cache: &mut KvCache,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
        edge0_moe: Option<&[Edge0MoeWeights<'_>]>,
    ) -> Result<Vec<f32>, String> {
        // Qwen4 has its own residual-stream graph (hyper-connections + PLE).
        if self.config.qwen4.is_some() {
            return self.forward_qwen4_impl(
                n_tokens,
                base_position,
                kv_cache,
                scratch,
                pool,
                mrope_positions,
            );
        }
        let edge0 = edge0_moe.is_some();
        // Quantization boundaries amplify small reassociations into different experts.
        let _numerics = crate::ops::ScalarDispatchScope::new(self.config.reference_arithmetic());
        if mrope_positions.len() != n_tokens {
            return Err(format!(
                "Qwen3.5 position count mismatch: tokens={n_tokens}, positions={}",
                mrope_positions.len()
            ));
        }

        // ---- GPU dispatch (decode-only; prefill falls through to CPU) ----
        // `forward_token` is single-token; the multimodal/text path's first
        // call is the prefill (n_tokens > 1), subsequent calls decode
        // (n_tokens == 1). We lazily build the session on the first decode.
        #[cfg(feature = "vulkan")]
        let gpu_allowed = !edge0
            && base_position.is_none()
            && n_tokens == 1
            && !crate::core::thread_pool::gpu_matmul_disabled();
        #[cfg(feature = "vulkan")]
        if gpu_allowed && self.gpu.is_none() {
            if let Some(context) = crate::ops::get_vulkan_context() {
                let cfg_probe = &self.config;
                let n_layer = cfg_probe.n_layer_impl();
                let stride = cfg_probe.n_head_kv * cfg_probe.key_length.max(cfg_probe.value_length);
                let capacity = match kv_cache {
                    KvCache::F32(c) if n_layer > 0 && stride > 0 => c.k.len() / n_layer / stride,
                    KvCache::F16(c) if n_layer > 0 && stride > 0 => c.k.len() / n_layer / stride,
                    _ => 0,
                };
                if capacity > 0 {
                    match Qwen35VulkanSession::try_new(self, capacity, context) {
                        Ok(Some(gpu)) => {
                            eprintln!("[GPU] Qwen3.5 Vulkan session ready (capacity={capacity})");
                            self.gpu = Some(gpu);
                        }
                        Ok(None) => {}
                        Err(error) => {
                            eprintln!(
                                "[GPU] Qwen3.5 Vulkan session init failed: {error}. Falling back to CPU."
                            );
                        }
                    }
                }
            }
        }

        #[cfg(feature = "vulkan")]
        if gpu_allowed {
            if let Some(gpu) = self.gpu.as_mut() {
                let gpu_capacity = gpu.capacity;
                let cache_position = mrope_positions[0][0];
                let mrope_pos = mrope_positions[0];
                let cfg = &self.config;
                let stride = cfg.n_head_kv * cfg.key_length.max(cfg.value_length);
                let input = &scratch.x[..cfg.n_embd];
                enum DispatchOutcome {
                    Logits(Vec<f32>),
                    Failed,
                }
                let outcome = {
                    let result = gpu.forward_token(input, cache_position, mrope_pos);
                    match result {
                        Ok(result) => {
                            let commit_result = crate::vulkan::qwen35::commit_shadow_state(
                                kv_cache,
                                &mut scratch.conv_states,
                                &mut scratch.ssm_states,
                                cache_position,
                                gpu_capacity,
                                stride,
                                result.k_delta,
                                result.v_delta,
                                result.conv_state,
                                result.ssm_state,
                            );
                            if let Err(error) = commit_result {
                                eprintln!(
                                    "[GPU] Qwen3.5 Vulkan commit failed: {error}. Falling back to CPU."
                                );
                                DispatchOutcome::Failed
                            } else {
                                let mut out = vec![0.0f32; cfg.vocab_size];
                                let n = result.logits.len().min(cfg.vocab_size);
                                out[..n].copy_from_slice(&result.logits[..n]);
                                DispatchOutcome::Logits(out)
                            }
                        }
                        Err(error) => {
                            eprintln!(
                                "[GPU] Qwen3.5 Vulkan forward_token failed: {error}. Falling back to CPU."
                            );
                            DispatchOutcome::Failed
                        }
                    }
                };
                match outcome {
                    DispatchOutcome::Logits(out) => {
                        if let Some(gpu) = self.gpu.as_mut() {
                            gpu.commit_token();
                        }
                        return Ok(out);
                    }
                    DispatchOutcome::Failed => {
                        if let Some(gpu) = self.gpu.as_mut() {
                            gpu.abort_token();
                        }
                        self.gpu = None;
                        // fall through to CPU
                    }
                }
            }
        }
        // ---- end GPU dispatch ----

        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let n_layer = cfg.n_layer_impl();
        let eps = cfg.norm_eps;
        let profile = std::env::var("PROFILE_QWEN35").is_ok();
        let mut t_attn: f64 = 0.0;
        let mut t_ffn: f64 = 0.0;
        #[cfg(feature = "parity-trace")]
        let first_dense_layer = self.config.is_recurrent.iter().position(|value| !*value);
        #[cfg(feature = "parity-trace")]
        let trace_layer = {
            // Extra layers named by RMI_QWEN35_TRACE_LAYERS, on top of the
            // defaults. Bisecting a divergence needs the layers in between, and
            // hardcoding one into this predicate would mean editing production
            // code to look at a different layer each time.
            //
            // The defaults are layer 0, the first dense layer and the last. That
            // set is not enough: the per-layer profile said layer 0 matches and
            // layer 3 does not, which locates a difference between two layers and
            // not the layer that caused it.
            let mut extra: Vec<usize> = Vec::new();
            if let Ok(spec) = std::env::var("RMI_QWEN35_TRACE_LAYERS") {
                for part in spec.split(',') {
                    if let Ok(layer) = part.trim().parse::<usize>() {
                        extra.push(layer);
                    }
                }
            }
            move |layer: usize| {
                extra.contains(&layer)
                    || layer == 0
                    || first_dense_layer == Some(layer)
                    || layer + 1 == n_layer
            }
        };

        #[cfg(feature = "parity-trace")]
        if edge0 {
            parity_trace::report(parity_trace::checkpoint_rows(
                "edge0.embedding",
                None,
                &[n_tokens, n_embd],
                &scratch.x[..n_tokens * n_embd],
            ));
        }

        for il in 0..n_layer {
            let layer = &self.layers[il];
            let is_recr = cfg.is_recurrent[il];

            // The per-layer capture: the residual stream at the top of the
            // iteration is exactly the layer's input — the same rows
            // `llama_get_embeddings_layer_inp` hands upstream's draft. A
            // DSpark sidecar fuses the hidden states of the layers it names;
            // the multi-layer feature extraction hands a consumer the
            // residual stream at a chosen layer boundary.
            if scratch.layer_capture_active {
                if let Some(slot) = scratch.layer_capture_at.get(il).copied().flatten() {
                    let at = slot * n_tokens * n_embd;
                    let end = at + n_tokens * n_embd;
                    if end <= scratch.layer_capture_hidden.len() {
                        scratch.layer_capture_hidden[at..end]
                            .copy_from_slice(&scratch.x[..n_tokens * n_embd]);
                    }
                }
            }

            for t in 0..n_tokens {
                let off = t * n_embd;
                scratch.normed_buf[off..off + n_embd]
                    .copy_from_slice(&scratch.x[off..off + n_embd]);
                crate::ops::rms_norm_inplace(
                    &mut scratch.normed_buf[off..off + n_embd],
                    &layer.attn_norm,
                    eps,
                );
            }
            #[cfg(feature = "parity-trace")]
            if edge0 && trace_layer(il) {
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("edge0.norm-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.normed_buf[..n_tokens * n_embd],
                ));
            }
            #[cfg(feature = "parity-trace")]
            if !is_recr && trace_layer(il) {
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("attn_norm-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.normed_buf[..n_tokens * n_embd],
                ));
            }

            let t0 = std::time::Instant::now();
            let normed_ptr = scratch.normed_buf.as_ptr();
            let normed_len = n_tokens * n_embd;
            let attn_out = if is_recr {
                let normed_input = unsafe { std::slice::from_raw_parts(normed_ptr, normed_len) };
                #[cfg(feature = "parity-trace")]
                {
                    self.forward_recurrent_layer(
                        il,
                        il,
                        RecurrentInput::Project(normed_input),
                        n_tokens,
                        scratch,
                        pool,
                        edge0,
                        false,
                        None,
                        trace_layer(il),
                    )?
                }
                #[cfg(not(feature = "parity-trace"))]
                {
                    self.forward_recurrent_layer(
                        il,
                        il,
                        RecurrentInput::Project(normed_input),
                        n_tokens,
                        scratch,
                        pool,
                        edge0,
                        false,
                        None,
                    )?
                }
            } else {
                let normed_input = unsafe { std::slice::from_raw_parts(normed_ptr, normed_len) };
                #[cfg(feature = "parity-trace")]
                {
                    self.forward_dense_attn_layer(
                        il,
                        il,
                        normed_input,
                        n_tokens,
                        kv_cache,
                        scratch,
                        pool,
                        mrope_positions,
                        base_position,
                        self.interleaved_mrope,
                        trace_layer(il),
                    )
                }
                #[cfg(not(feature = "parity-trace"))]
                {
                    self.forward_dense_attn_layer(
                        il,
                        il,
                        normed_input,
                        n_tokens,
                        kv_cache,
                        scratch,
                        pool,
                        mrope_positions,
                        base_position,
                        self.interleaved_mrope,
                    )
                }
            };
            t_attn += t0.elapsed().as_secs_f64();

            for t in 0..n_tokens {
                let off = t * n_embd;
                crate::ops::vec_add_into(
                    &attn_out[off..off + n_embd],
                    &mut scratch.x[off..off + n_embd],
                );
            }
            // The oracle emits `attn_residual` here; the layer loop above was
            // where the attention path ended for us, so the node that says
            // whether the out projection or the residual add moved the number
            // had no counterpart.
            #[cfg(feature = "parity-trace")]
            if trace_layer(il) {
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("attn_residual-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.x[..n_tokens * n_embd],
                ));
            }

            for t in 0..n_tokens {
                let off = t * n_embd;
                scratch.buf[off..off + n_embd].copy_from_slice(&scratch.x[off..off + n_embd]);
                crate::ops::rms_norm_inplace(
                    &mut scratch.buf[off..off + n_embd],
                    &layer.attn_post_norm,
                    eps,
                );
            }
            #[cfg(feature = "parity-trace")]
            if trace_layer(il) {
                // `attn_post_norm` is the FFN's input and therefore the MoE's
                // direct input -- the node that decides whether a later expert
                // divergence originated upstream or inside the experts. Only
                // edge0 was dumping it before, so a qwen35moe layer-3 router
                // difference could not be traced to its source: layer 0's
                // `ffn_moe_logits` is bit-exact while layer 3's is not, which
                // says the split happens between the layers, and without this
                // there was no checkpoint on either side to say where.
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("attn_post_norm-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.buf[..n_tokens * n_embd],
                ));
            }
            #[cfg(feature = "parity-trace")]
            if edge0 && trace_layer(il) {
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("edge0.moe_input-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.buf[..n_tokens * n_embd],
                ));
            }

            let t0 = std::time::Instant::now();
            let buf_ptr = scratch.buf.as_ptr();
            let buf_len = n_tokens * n_embd;
            let ffn_input = unsafe { std::slice::from_raw_parts(buf_ptr, buf_len) };
            let edge0_input = edge0_moe.map(|_| ffn_input.to_vec());
            // qwen35moe replaces the dense FFN wholesale, so snapshot the input
            // the same way: `forward_ffn_parallel` returns early without writing
            // `buf`, and the routed + shared expert output replaces it there.
            let qwen35moe = layer.moe.as_ref().zip(self.config.moe.as_ref());
            let qwen35moe_input = qwen35moe.map(|_| ffn_input.to_vec());
            self.forward_ffn_parallel(layer, ffn_input, n_tokens, scratch, pool, edge0);
            if let (Some((moe, cfg)), Some(input)) = (qwen35moe, &qwen35moe_input) {
                if !crate::ops::gpu_matmul_active()
                    && !crate::ops::kernel::f32_activations()
                    && !self.config.reference_arithmetic()
                    && !crate::ops::scalar_mode()
                {
                    let super::scratch::Qwen35Scratchpad {
                        buf,
                        prepared,
                        moe: moe_scratch,
                        ..
                    } = scratch;
                    let moe_scratch = moe_scratch
                        .as_mut()
                        .ok_or("qwen35moe scratch is not initialized")?;
                    super::moe::forward_qwen35moe_batch(
                        moe,
                        cfg,
                        cfg.weights_scale,
                        input,
                        n_tokens,
                        &mut buf[..n_tokens * n_embd],
                        prepared,
                        moe_scratch,
                        pool,
                        il,
                        base_position.unwrap_or(0),
                    )?;
                } else {
                    for token in 0..n_tokens {
                        let offset = token * n_embd;
                        super::moe::forward_qwen35moe_token(
                            moe,
                            cfg,
                            cfg.weights_scale,
                            &input[offset..offset + n_embd],
                            &mut scratch.buf[offset..offset + n_embd],
                            &mut scratch.prepared,
                            pool,
                            il,
                            base_position.unwrap_or(0) + token,
                        )?;
                    }
                }
            }
            if let Some(moe) = edge0_moe.map(|layers| &layers[il]) {
                let ffn_input = edge0_input.as_ref().unwrap();
                for token in 0..n_tokens {
                    let offset = token * n_embd;
                    forward_edge0_moe_token(
                        moe,
                        &ffn_input[offset..offset + n_embd],
                        &mut scratch.buf[offset..offset + n_embd],
                        &mut scratch.prepared,
                        pool,
                        il,
                        token,
                    )?;
                }
            }
            t_ffn += t0.elapsed().as_secs_f64();

            for t in 0..n_tokens {
                let off = t * n_embd;
                crate::ops::vec_add_into(
                    &scratch.buf[off..off + n_embd],
                    &mut scratch.x[off..off + n_embd],
                );
            }
            #[cfg(feature = "parity-trace")]
            {
                // Named `l_out` to match the oracle (qwen35moe.cpp line 222,
                // the last cb of the layer). `scratch.x` is the layer output
                // after the FFN residual, which is exactly that node.
                parity_trace::report(parity_trace::checkpoint_rows(
                    &format!("l_out-{il}"),
                    Some(il),
                    &[n_tokens, n_embd],
                    &scratch.x[..n_tokens * n_embd],
                ));
            }
        }

        if profile {
            let total = t_attn + t_ffn;
            eprintln!(
                "PROFILE: attn={:.1}% ({:.3}s) ffn={:.1}% ({:.3}s)",
                t_attn / total * 100.0,
                t_attn,
                t_ffn / total * 100.0,
                t_ffn
            );
        }

        for t in 0..n_tokens {
            let off = t * n_embd;
            scratch.normed_buf[off..off + n_embd].copy_from_slice(&scratch.x[off..off + n_embd]);
            crate::ops::rms_norm_inplace(
                &mut scratch.normed_buf[off..off + n_embd],
                &self.output_norm,
                eps,
            );
        }

        #[cfg(feature = "parity-trace")]
        let trace_all = super::trace::token_major();
        #[cfg(not(feature = "parity-trace"))]
        let trace_all = false;
        if scratch.hidden_only && !trace_all {
            scratch.logits_rows_collected = false;
            return Ok(Vec::new());
        }
        let mut result = vec![0.0f32; cfg.vocab_size];
        if scratch.collect_all_logits && !trace_all && n_tokens > 1 {
            // Every row's logits in one projection: the vocabulary matrix is
            // 1.3 GB in Q8_0, so projecting the rows one at a time reads it
            // once per row. The batched kernel reads it once and serves the
            // rows from the tile, and its values are the per-row kernel's.
            let normed = &scratch.normed_buf[..n_tokens * n_embd];
            scratch.logits_rows.resize(n_tokens * cfg.vocab_size, 0.0);
            scratch
                .prepared
                .prepare(
                    normed,
                    n_tokens,
                    n_embd,
                    self.output_weight.needs_q8_0_activation(),
                    self.output_weight.uses_q8_k(),
                )
                .expect("validated Qwen3.5 output projection shape");
            scratch
                .prepared
                .matmul(&self.output_weight, normed, &mut scratch.logits_rows, pool)
                .expect("validated Qwen3.5 output projection shape");
            result.copy_from_slice(
                &scratch.logits_rows[(n_tokens - 1) * cfg.vocab_size..n_tokens * cfg.vocab_size],
            );
            scratch.logits_rows_collected = true;
        } else {
            scratch.logits_rows_collected = false;
            for row in if trace_all {
                0..n_tokens
            } else {
                n_tokens - 1..n_tokens
            } {
                let last_normed = &scratch.normed_buf[row * n_embd..(row + 1) * n_embd];
                #[cfg(feature = "parity-trace")]
                parity_trace::report(parity_trace::checkpoint_row(
                    row,
                    "result_norm",
                    None,
                    &[n_embd],
                    last_normed,
                ));
                self.output_weight.quantize_and_matmul_with_scratch(
                    last_normed,
                    &mut scratch.q8k_buf,
                    &mut scratch.q8_buf,
                    &mut scratch.scale_buf,
                    &mut scratch.matmul_out,
                    pool,
                );
                let n = scratch.matmul_out.len().min(cfg.vocab_size);
                result[..n].copy_from_slice(&scratch.matmul_out[..n]);
                #[cfg(feature = "parity-trace")]
                parity_trace::report(parity_trace::checkpoint_row(
                    row,
                    "result_output",
                    None,
                    &[cfg.vocab_size],
                    &result[..cfg.vocab_size],
                ));
            }
        }
        Ok(result)
    }

    pub(crate) fn forward_dense_attn_layer(
        &self,
        il: usize,
        cache_slot: usize,
        input: &[f32],
        n_tokens: usize,
        kv_cache: &mut KvCache,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
        base_position: Option<usize>,
        interleaved_mrope: bool,
        #[cfg(feature = "parity-trace")] trace_layer: bool,
    ) -> Vec<f32> {
        self.forward_dense_attn_layer_with(
            &self.layers[il],
            il,
            cache_slot,
            self.config.n_layer_impl(),
            input,
            n_tokens,
            kv_cache,
            scratch,
            pool,
            mrope_positions,
            base_position,
            interleaved_mrope,
            None,
            None,
            false,
            #[cfg(feature = "parity-trace")]
            trace_layer,
        )
    }

    /// Attention with explicit weights and KV layout. An optional list per
    /// query restricts attention to original KV rows; an empty list is dense.
    /// With `cache_only`, writes the identical projected K/V rows and returns
    /// an empty vector without evaluating any attention scores or output.
    ///
    /// The main stack passes its own layer and its own cache layout. The MTP
    /// head passes the block after the main stack and a cache of its own --
    /// llama.cpp gives the draft context a separate KV cache as well, so the
    /// draft block attends over the drafted positions, not over the target's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_dense_attn_layer_with(
        &self,
        layer: &super::weights::Qwen35LayerWeights<'a>,
        il: usize,
        cache_slot: usize,
        cache_layers: usize,
        input: &[f32],
        n_tokens: usize,
        kv_cache: &mut KvCache,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        mrope_positions: &[[usize; 4]],
        base_position: Option<usize>,
        interleaved_mrope: bool,
        rope_coefficients: Option<&[f32]>,
        selected_rows: Option<&[Vec<usize>]>,
        cache_only: bool,
        #[cfg(feature = "parity-trace")] trace_layer: bool,
    ) -> Vec<f32> {
        let profile = std::env::var("PROFILE_QWEN35").is_ok();
        let cfg: &Qwen35Config = &self.config;
        let n_embd = cfg.n_embd;
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let n_embd_head = cfg.n_embd_head();
        let eps = cfg.norm_eps;
        let _nth = pool.n_threads();
        let wq = layer.wq.as_ref().unwrap();
        let wk = layer.wk.as_ref().unwrap();
        let wv = layer.wv.as_ref().unwrap();
        let wo = layer.wo.as_ref().unwrap();
        let q_norm_w = layer.attn_q_norm.as_ref().unwrap();
        let k_norm_w = layer.attn_k_norm.as_ref().unwrap();
        let q_dim = n_embd_head * n_head * 2;
        let k_dim = n_embd_head * n_head_kv;
        let v_dim = n_embd_head * n_head_kv;
        let n_embd_heads_total = n_embd_head * n_head;

        let mut t_qkv: f64 = 0.0;
        let mut t_score: f64 = 0.0;
        let mut t_wo: f64 = 0.0;
        let q8k_required = wq.uses_q8_k() || wk.uses_q8_k() || wv.uses_q8_k();
        assert!(
            !q8k_required || n_embd % crate::ops::quant::QK_K == 0,
            "Qwen3.5 attention input width {n_embd} must be a multiple of {} for K-quant weights",
            crate::ops::quant::QK_K
        );

        let t0 = std::time::Instant::now();
        // The projections can run on the device. They are the bulk of the
        // layer's traffic -- 730 MB per token for the whole model -- and
        // the host dequantises the Q8_0 blocks before every multiply, so
        // they are also the bulk of the host's attention time. The device
        // does the same dot product with an int8 pipeline.
        //
        // Only the projections move: the normalisation, the rotary
        // embedding, the key-value cache and the reduction over the cache
        // stay here, so the numbers the host works with are the ones the
        // host would have produced, up to the accumulation order of the
        // dot product.
        #[cfg(feature = "vulkan")]
        let projected_on_device = {
            // The device chain projects the layer as part of the layer's
            // head submission, so the values are already in the buffers.
            if scratch
                .qwen4
                .as_ref()
                .is_some_and(|qwen4| qwen4.chain_projected)
            {
                true
            } else {
                let attention = scratch
                    .qwen4
                    .as_mut()
                    .and_then(|qwen4| qwen4.vulkan_attn.as_mut());
                match attention {
                    Some(attention) => match attention.project(
                        il,
                        n_tokens,
                        input,
                        &mut scratch.q_buf[..n_tokens * q_dim],
                        &mut scratch.k_buf[..n_tokens * k_dim],
                        &mut scratch.v_buf[..n_tokens * v_dim],
                    ) {
                        Ok(()) => true,
                        Err(error) => {
                            // The host can always do the projection, so a
                            // device failure is a fallback, not an error.
                            attention.disable(&error);
                            false
                        }
                    },
                    None => false,
                }
            }
        };
        #[cfg(not(feature = "vulkan"))]
        let projected_on_device = false;
        if !projected_on_device {
            let need_q8 = [wq, wk, wv]
                .iter()
                .any(|weight| weight.needs_q8_0_activation());
            scratch
                .prepared
                .prepare(input, n_tokens, n_embd, need_q8, q8k_required)
                .expect("validated Qwen3.5 dense projection shape");
            scratch
                .prepared
                .matmul_group(
                    input,
                    [
                        (wq, &mut scratch.q_buf[..n_tokens * q_dim]),
                        (wk, &mut scratch.k_buf[..n_tokens * k_dim]),
                        (wv, &mut scratch.v_buf[..n_tokens * v_dim]),
                    ],
                    pool,
                )
                .expect("validated Qwen3.5 dense projection shape");
        }
        t_qkv += t0.elapsed().as_secs_f64();

        // The gate cannot be read off the oracle's attention path: llama.cpp
        // takes it as a view of the fused QG projection and then fuses sigmoid
        // into the following mul, so no scheduled node carries it. Two nodes
        // that *are* scheduled do, and between them they bracket the gate:
        //
        //   Qcur_full     the fused projection, [q(256), gate(256)] per head
        //   gate_reshaped the gate half alone, after ggml_cont_2d
        //
        // q_buf is the counterpart of Qcur_full with the same interleaving.
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Qcur_full-{il}"),
                Some(il),
                &[n_tokens, n_head, n_embd_head * 2],
                &scratch.q_buf[..n_tokens * q_dim],
            ));
            let mut gate_trace: Vec<f32> = Vec::with_capacity(n_tokens * n_head * n_embd_head);
            for token in 0..n_tokens {
                for head in 0..n_head {
                    let offset = token * q_dim + head * n_embd_head * 2 + n_embd_head;
                    gate_trace.extend_from_slice(&scratch.q_buf[offset..offset + n_embd_head]);
                }
            }
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("gate_reshaped-{il}"),
                Some(il),
                &[n_tokens, n_head, n_embd_head],
                &gate_trace,
            ));
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Vcur-{il}"),
                Some(il),
                &[n_tokens, n_head_kv, n_embd_head],
                &scratch.v_buf[..n_tokens * v_dim],
            ));
        }

        for t in 0..n_tokens {
            for h in 0..n_head {
                let q_off = t * q_dim + h * n_embd_head * 2;
                crate::ops::rms_norm_inplace(
                    &mut scratch.q_buf[q_off..q_off + n_embd_head],
                    q_norm_w,
                    eps,
                );
            }
            for h in 0..n_head_kv {
                crate::ops::rms_norm_inplace(
                    &mut scratch.k_buf[t * k_dim + h * n_embd_head..][..n_embd_head],
                    k_norm_w,
                    eps,
                );
            }
        }
        #[cfg(feature = "parity-trace")]
        let mut q_trace = Vec::with_capacity(n_tokens * n_head * n_embd_head);
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            for token in 0..n_tokens {
                for head in 0..n_head {
                    let offset = token * q_dim + head * n_embd_head * 2;
                    q_trace.extend_from_slice(&scratch.q_buf[offset..offset + n_embd_head]);
                }
            }
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Qcur_normed-{il}"),
                Some(il),
                &[n_tokens, n_head, n_embd_head],
                &q_trace,
            ));
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Kcur_normed-{il}"),
                Some(il),
                &[n_tokens, n_head_kv, n_embd_head],
                &scratch.k_buf[..n_tokens * k_dim],
            ));
        }

        let kv_pos = base_position
            .unwrap_or_else(|| kv_cache_pos(kv_cache, cache_slot, k_dim, cache_layers));
        let sections = cfg.rope_dimension_sections;
        let use_mrope = sections[0] > 0 && sections[1] > 0;
        if let Some(coefficients) = rope_coefficients {
            assert_eq!(coefficients.len(), n_tokens * cfg.rope_dimension_count);
        }
        let apply_mrope = |head: &mut [f32], positions, token: usize| {
            if let Some(coefficients) = rope_coefficients {
                let dim = cfg.rope_dimension_count;
                let row = &coefficients[token * dim..(token + 1) * dim];
                crate::ops::rope::neox::rope_neox_apply_coefficients(
                    head,
                    dim,
                    &row[..dim / 2],
                    &row[dim / 2..],
                );
            } else if interleaved_mrope {
                rope_mrope_interleaved(
                    head,
                    positions,
                    sections,
                    cfg.rope_dimension_count,
                    cfg.rope_freq_base,
                    cfg.rope_dimension_count,
                );
            } else {
                rope_mrope(
                    head,
                    positions,
                    sections,
                    cfg.rope_dimension_count,
                    cfg.rope_freq_base,
                );
            }
        };
        for t in 0..n_tokens {
            let positions = mrope_positions[t];
            for h in 0..n_head {
                let q_off = t * q_dim + h * n_embd_head * 2;
                if use_mrope || rope_coefficients.is_some() {
                    apply_mrope(
                        &mut scratch.q_buf[q_off..q_off + cfg.rope_dimension_count],
                        positions,
                        t,
                    );
                } else {
                    rope_neox_inplace(
                        &mut scratch.q_buf[q_off..q_off + cfg.rope_dimension_count],
                        positions[0],
                        cfg.rope_dimension_count,
                        cfg.rope_freq_base,
                    );
                }
            }
            for h in 0..n_head_kv {
                let k_off = t * k_dim + h * n_embd_head;
                if use_mrope || rope_coefficients.is_some() {
                    apply_mrope(
                        &mut scratch.k_buf[k_off..k_off + cfg.rope_dimension_count],
                        positions,
                        t,
                    );
                } else {
                    rope_neox_inplace(
                        &mut scratch.k_buf[k_off..k_off + cfg.rope_dimension_count],
                        positions[0],
                        cfg.rope_dimension_count,
                        cfg.rope_freq_base,
                    );
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        let mut q_trace = Vec::with_capacity(n_tokens * n_head * n_embd_head);
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            for token in 0..n_tokens {
                for head in 0..n_head {
                    let offset = token * q_dim + head * n_embd_head * 2;
                    q_trace.extend_from_slice(&scratch.q_buf[offset..offset + n_embd_head]);
                }
            }
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Qcur-{il}"),
                Some(il),
                &[n_tokens, n_head, n_embd_head],
                &q_trace,
            ));
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("Kcur-{il}"),
                Some(il),
                &[n_tokens, n_head_kv, n_embd_head],
                &scratch.k_buf[..n_tokens * k_dim],
            ));
        }

        kv_cache_store(
            kv_cache,
            cache_slot,
            cache_layers,
            n_head_kv,
            n_embd_head,
            &scratch.k_buf[..n_tokens * k_dim],
            &scratch.v_buf[..n_tokens * v_dim],
            k_dim,
            v_dim,
            kv_pos,
        );
        if cache_only {
            return Vec::new();
        }
        let _n_kv = kv_pos + n_tokens;
        let scale = 1.0 / (n_embd_head as f32).sqrt();

        let (k_len, v_len) = match kv_cache {
            KvCache::F32(c) => (c.k.len() / cache_layers, c.v.len() / cache_layers),
            KvCache::F16(c) => (c.k.len() / cache_layers, c.v.len() / cache_layers),
        };

        let t0 = std::time::Instant::now();
        for t in 0..n_tokens {
            // A bidirectional tower's query sees the whole window, not only
            // the rows before it. The diffusion transformer's main tower is
            // the one such tower in the repository; every language model is
            // causal, so the flag is false everywhere else.
            let visible = if cfg.bidirectional {
                kv_pos + n_tokens
            } else {
                kv_pos + t + 1
            };
            let selected = selected_rows
                .map(|rows| rows[t].as_slice())
                .filter(|row| !row.is_empty());
            let n_attend = selected.map_or(visible, <[usize]>::len);
            debug_assert!(selected.is_none_or(|rows| rows.iter().all(|&row| row < visible)));
            for h in 0..n_head {
                let q_off = t * q_dim + h * n_embd_head * 2;
                let kv_h = h / (n_head / n_head_kv);
                let n_padded = n_attend.div_ceil(256) * 256;
                for s in 0..n_attend {
                    let cell = selected.map_or(s, |rows| rows[s]);
                    let k_off = cache_slot * k_len + cell * k_dim + kv_h * n_embd_head;
                    let q = &scratch.q_buf[q_off..q_off + n_embd_head];
                    let range = k_off..k_off + n_embd_head;
                    let dot = match kv_cache {
                        KvCache::F32(c) => dot_f32(q, &c.k[range], n_embd_head),
                        KvCache::F16(c) => crate::ops::dot_f16_f32(q, &c.k[range], n_embd_head),
                    };
                    scratch.score_buf[s] = dot * scale;
                }
                scratch.score_buf[n_attend..n_padded].fill(f32::NEG_INFINITY);
                softmax_inplace(&mut scratch.score_buf[..n_padded]);
                let out_base = t * n_embd_heads_total + h * n_embd_head;
                // Pad the reduction even when the physical cache is shorter than
                // ggml's row. Otherwise changing the generation limit changes
                // the SIMD reduction order and therefore the prompt logits.
                let v_capacity = v_len / (n_head_kv * n_embd_head);
                let v_layer_base = cache_slot * v_len + kv_h * (n_embd_head * v_capacity);
                scratch.attention_value_buf[n_attend..n_padded].fill(0.0);
                for d in 0..n_embd_head {
                    let v_col_start = v_layer_base + d * v_capacity;
                    let values = &mut scratch.attention_value_buf[..n_attend];
                    // Only storage precision differs: decode F16 into the
                    // same padded F32 row used for both dense and selected V.
                    match (&*kv_cache, selected) {
                        (KvCache::F16(c), Some(rows)) => {
                            for (dst, &cell) in values.iter_mut().zip(rows) {
                                *dst = crate::ops::f16_to_f32(c.v[v_col_start + cell]);
                            }
                        }
                        (KvCache::F16(c), None) => crate::ops::f16_slice_to_f32(
                            &c.v[v_col_start..v_col_start + n_attend],
                            values,
                        ),
                        (KvCache::F32(c), Some(rows)) => {
                            for (dst, &cell) in values.iter_mut().zip(rows) {
                                *dst = c.v[v_col_start + cell];
                            }
                        }
                        (KvCache::F32(c), None) => {
                            values.copy_from_slice(&c.v[v_col_start..v_col_start + n_attend]);
                        }
                    }
                    scratch.attn_out_buf[out_base + d] = dot_f32(
                        &scratch.attention_value_buf[..n_padded],
                        &scratch.score_buf[..n_padded],
                        n_padded,
                    );
                }
            }
        }
        t_score += t0.elapsed().as_secs_f64();

        // `attn_pregate` is the attention core's output before the gate. With one
        // cached token the softmax is [1, 0, 0, ...], so this ought to be
        // exactly Vcur; the node exists to check that rather than assume it.
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("attn_pregate-{il}"),
                Some(il),
                &[n_tokens, n_embd_heads_total],
                &scratch.attn_out_buf[..n_tokens * n_embd_heads_total],
            ));
        }

        for t in 0..n_tokens {
            for h in 0..n_head {
                let gate_off = t * q_dim + h * n_embd_head * 2 + n_embd_head;
                let out_off = t * n_embd_heads_total + h * n_embd_head;
                let gate = &mut scratch.q_buf[gate_off..gate_off + n_embd_head];
                let attn_out = &mut scratch.attn_out_buf[out_off..out_off + n_embd_head];
                sigmoid_inplace(gate);
                for d in 0..n_embd_head {
                    attn_out[d] *= gate[d];
                }
            }
        }
        // `attn_gated` is the first node on the attention path that both sides
        // can observe. It comes after the value reduction and the sigmoid gate.
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("attn_gated-{il}"),
                Some(il),
                &[n_tokens, n_embd_heads_total],
                &scratch.attn_out_buf[..n_tokens * n_embd_heads_total],
            ));
        }

        let mut result = vec![0.0f32; n_tokens * n_embd];
        let t0 = std::time::Instant::now();
        let wo_input = &scratch.attn_out_buf[..n_tokens * n_embd_heads_total];
        scratch
            .prepared
            .prepare(
                wo_input,
                n_tokens,
                n_embd_heads_total,
                wo.needs_q8_0_activation(),
                wo.uses_q8_k(),
            )
            .expect("validated Qwen3.5 output projection shape");
        scratch
            .prepared
            .matmul(wo, wo_input, &mut result, pool)
            .expect("validated Qwen3.5 output projection shape");
        t_wo += t0.elapsed().as_secs_f64();
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("attn_output-{il}"),
                Some(il),
                &[n_tokens, n_embd],
                &result,
            ));
        }
        if profile {
            eprintln!(
                "  dense_attn[{}]: qkv={:.3}s score={:.3}s wo={:.3}s",
                il, t_qkv, t_score, t_wo
            );
        }
        result
    }

    /// Put the recurrent state back where the committed tokens leave it.
    ///
    /// The GDN and short-convolution layers carry their state from token to
    /// token, so a rejected draft advances it. The state is a function of
    /// the incoming state and the layer's input, and the dense layers do
    /// not touch it, so restoring the state from before the verification and
    /// replaying only the recurrent layers over the accepted rows (with the
    /// projections the forward captured) reproduces it exactly -- without
    /// re-running the whole model.
    ///
    /// The replay reuses the captured projections instead of computing them
    /// again: the projections are the recurrent layer's biggest weight read
    /// (86 MB per layer in Q8_0), and the state update does not need them
    /// recomputed -- only the rows the forward already produced.
    ///
    /// `n_rows` is how many of the captured rows belong to the accepted
    /// prefix.
    pub(crate) fn replay_recurrent_state(
        &self,
        n_rows: usize,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
    ) -> Result<(), String> {
        let cfg = &self.config;
        let conv_dim = cfg.conv_dim();
        let num_v_heads = cfg.ssm_dt_rank;
        let qkv_width = n_rows * conv_dim;
        let head_width = n_rows * num_v_heads;
        for il in 0..self.config.n_layer_impl() {
            if !self.config.is_recurrent.get(il).copied().unwrap_or(false) {
                continue;
            }
            let Some(captured) = scratch.recurrent_replay.get(il) else {
                return Err(format!(
                    "Qwen3.5 recurrent layer {il} has no captured rows to replay"
                ));
            };
            if captured.qkv.len() < qkv_width || captured.beta.len() < head_width {
                return Err(format!(
                    "Qwen3.5 recurrent layer {il} captured {} qkv and {} head values, need {qkv_width} and {head_width}",
                    captured.qkv.len(),
                    captured.beta.len()
                ));
            }
            // Put the captured rows where the layer's projection would have
            // put them: the state update reads them from there.
            scratch.qkv_buf[..qkv_width].copy_from_slice(&captured.qkv[..qkv_width]);
            scratch.beta_buf[..head_width].copy_from_slice(&captured.beta[..head_width]);
            scratch.alpha_buf[..head_width].copy_from_slice(&captured.alpha[..head_width]);
            #[cfg(feature = "parity-trace")]
            self.forward_recurrent_layer(
                il,
                il,
                RecurrentInput::Reuse,
                n_rows,
                scratch,
                pool,
                false,
                false,
                None,
                false,
            )?;
            #[cfg(not(feature = "parity-trace"))]
            self.forward_recurrent_layer(
                il,
                il,
                RecurrentInput::Reuse,
                n_rows,
                scratch,
                pool,
                false,
                false,
                None,
            )?;
        }
        Ok(())
    }

    pub(crate) fn forward_recurrent_layer(
        &self,
        il: usize,
        cache_slot: usize,
        input: RecurrentInput<'_>,
        n_tokens: usize,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        edge0: bool,
        repeat_interleave: bool,
        normalize_qk: Option<fn(&mut [f32], f32)>,
        #[cfg(feature = "parity-trace")] trace_layer: bool,
    ) -> Result<Vec<f32>, String> {
        let profile = std::env::var("PROFILE_QWEN35").is_ok();
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let d_inner = cfg.ssm_d_inner;
        let head_k_dim = cfg.ssm_d_state;
        let num_k_heads = cfg.ssm_n_group;
        let num_v_heads = cfg.ssm_dt_rank;
        let head_v_dim = d_inner / num_v_heads;
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();
        let conv_dim = cfg.conv_dim();
        let d_conv = cfg.ssm_d_conv;
        let eps = cfg.norm_eps;
        let normalize_qk = normalize_qk.unwrap_or(gdn_l2_norm);

        let layer = &self.layers[il];
        let wqkv = layer.wqkv.as_ref().unwrap();
        let wqkv_gate = layer.wqkv_gate.as_ref().unwrap();
        let ssm_conv1d = layer.ssm_conv1d.as_ref().unwrap();
        let ssm_dt = layer.ssm_dt.as_ref().unwrap();
        let ssm_a = layer.ssm_a.as_ref().unwrap();
        let ssm_beta = layer.ssm_beta.as_ref().unwrap();
        let ssm_alpha = layer.ssm_alpha.as_ref().unwrap();
        let ssm_norm_w = layer.ssm_norm.as_ref().unwrap();
        let ssm_out = layer.ssm_out.as_ref().unwrap();

        let t0 = std::time::Instant::now();
        match input {
            RecurrentInput::Project(input) => {
                let projections = [wqkv, wqkv_gate, ssm_beta, ssm_alpha];
                let need_q8 = projections
                    .iter()
                    .any(|weight| weight.needs_q8_0_activation());
                let need_q8k = projections.iter().any(|weight| weight.uses_q8_k());
                scratch
                    .prepared
                    .prepare(input, n_tokens, n_embd, need_q8, need_q8k)
                    .expect("validated Qwen3.5 recurrent projection shape");
                scratch
                    .prepared
                    .matmul_group(
                        input,
                        [
                            (wqkv, &mut scratch.qkv_buf[..n_tokens * conv_dim]),
                            (wqkv_gate, &mut scratch.z_buf[..n_tokens * value_dim]),
                            (ssm_beta, &mut scratch.beta_buf[..n_tokens * num_v_heads]),
                            (ssm_alpha, &mut scratch.alpha_buf[..n_tokens * num_v_heads]),
                        ],
                        pool,
                    )
                    .expect("validated Qwen3.5 recurrent projection shape");
                #[cfg(feature = "parity-trace")]
                if edge0 && trace_layer {
                    parity_trace::report(parity_trace::checkpoint_rows(
                        &format!("edge0.qkv-{il}"),
                        Some(il),
                        &[n_tokens, conv_dim],
                        &scratch.qkv_buf[..n_tokens * conv_dim],
                    ));
                    parity_trace::report(parity_trace::checkpoint_rows(
                        &format!("edge0.z-{il}"),
                        Some(il),
                        &[n_tokens, value_dim],
                        &scratch.z_buf[..n_tokens * value_dim],
                    ));
                }
                for t in 0..n_tokens {
                    let n_beta = num_v_heads;
                    sigmoid_inplace(
                        &mut scratch.beta_buf[t * num_v_heads..t * num_v_heads + n_beta],
                    );
                    for v in 0..num_v_heads {
                        let a_biased =
                            scratch.alpha_buf[t * num_v_heads + v] + ssm_dt[v % ssm_dt.len()];
                        scratch.alpha_buf[t * num_v_heads + v] =
                            softplus_f32(a_biased) * ssm_a[v % ssm_a.len()];
                    }
                }
                if std::env::var("RMI_SSM_DUMP").is_ok() && il == 0 {
                    use std::io::Write as _;
                    let nb = n_tokens * num_v_heads;
                    for (nm, buf) in [
                        ("beta_sigmoid", &scratch.beta_buf[..nb]),
                        ("a_softplus", &scratch.alpha_buf[..nb]),
                    ] {
                        let bytes: Vec<u8> = buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(format!("rust_{nm}.bin"))
                        {
                            let _ = f.write_all(&bytes);
                        }
                    }
                }
                #[cfg(feature = "parity-trace")]
                if edge0 && trace_layer {
                    parity_trace::report(parity_trace::checkpoint_rows(
                        &format!("edge0.beta-{il}"),
                        Some(il),
                        &[n_tokens, num_v_heads],
                        &scratch.beta_buf[..n_tokens * num_v_heads],
                    ));
                }
                if scratch.capture_recurrent_replay {
                    // Keep what the state update consumes, so a rollback can
                    // replay the state alone instead of projecting the rows
                    // again (the projections are the layer's biggest weight
                    // read, and the rollback does not need the layer's
                    // output).
                    let slot = &mut scratch.recurrent_replay[il];
                    slot.qkv.clear();
                    slot.qkv
                        .extend_from_slice(&scratch.qkv_buf[..n_tokens * conv_dim]);
                    slot.beta.clear();
                    slot.beta
                        .extend_from_slice(&scratch.beta_buf[..n_tokens * num_v_heads]);
                    slot.alpha.clear();
                    slot.alpha
                        .extend_from_slice(&scratch.alpha_buf[..n_tokens * num_v_heads]);
                }
            }
            RecurrentInput::Reuse => {
                // A rollback: the projections are already in the scratch
                // buffers, copied there from the captured rows.
            }
        }
        let t_matmul = t0.elapsed().as_secs_f64();

        let tc0 = std::time::Instant::now();
        let conv_state = &mut scratch.conv_states[cache_slot];
        #[cfg(feature = "parity-trace")]
        let mut conv_raw = if trace_layer {
            vec![0.0f32; n_tokens * conv_dim]
        } else {
            Vec::new()
        };
        for t in 0..n_tokens {
            let qkv_off = t * conv_dim;
            for c in 0..conv_dim {
                for k in 0..d_conv - 1 {
                    conv_state[k * conv_dim + c] = conv_state[(k + 1) * conv_dim + c];
                }
                conv_state[(d_conv - 1) * conv_dim + c] = scratch.qkv_buf[qkv_off + c];
            }
            for c in 0..conv_dim {
                let mut conv_val = 0.0f32;
                for k in 0..d_conv {
                    conv_val += ssm_conv1d[c * d_conv + k] * conv_state[k * conv_dim + c];
                }
                #[cfg(feature = "parity-trace")]
                if trace_layer {
                    conv_raw[t * conv_dim + c] = conv_val;
                }
                scratch.qkv_buf[qkv_off + c] = conv_val;
            }
            if edge0 {
                silu_inplace(&mut scratch.qkv_buf[qkv_off..qkv_off + conv_dim]);
            } else {
                silu_approx_inplace(&mut scratch.qkv_buf[qkv_off..qkv_off + conv_dim]);
            }
        }
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("conv_output_raw-{il}"),
                Some(il),
                &[n_tokens, conv_dim],
                &conv_raw,
            ));
        }

        for t in 0..n_tokens {
            let qkv_off = t * conv_dim;
            for h in 0..num_k_heads {
                for d in 0..head_k_dim {
                    scratch.q_buf[t * key_dim + h * head_k_dim + d] =
                        scratch.qkv_buf[qkv_off + h * head_k_dim + d];
                }
                for d in 0..head_k_dim {
                    scratch.k_buf2[t * key_dim + h * head_k_dim + d] =
                        scratch.qkv_buf[qkv_off + key_dim + h * head_k_dim + d];
                }
            }
            for h in 0..num_v_heads {
                for d in 0..head_v_dim {
                    scratch.v_buf2[t * value_dim + h * head_v_dim + d] =
                        scratch.qkv_buf[qkv_off + 2 * key_dim + h * head_v_dim + d];
                }
            }
        }
        // Emit complete, unnormalized rows once, independent of chunk size.
        // Before the q/k L2 norms. The oracle emits `q_conv` here (the
        // linear's output) and `q_conv_predelta` after the norm, so without
        // this the two checkpoints cannot say whether a difference came out
        // of the projection or out of the normalisation -- and those are
        // very different bugs.
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("q_conv_prenorm-{il}"),
                Some(il),
                &[n_tokens, key_dim],
                &scratch.q_buf[..n_tokens * key_dim],
            ));
        }
        for t in 0..n_tokens {
            for h in 0..num_k_heads {
                let q = &mut scratch.q_buf[t * key_dim + h * head_k_dim..][..head_k_dim];
                let k = &mut scratch.k_buf2[t * key_dim + h * head_k_dim..][..head_k_dim];
                if edge0 {
                    normalize_recurrent_qk(q, eps, 1.0 / head_k_dim as f32);
                    normalize_recurrent_qk(k, eps, 1.0 / (head_k_dim as f32).sqrt());
                } else {
                    normalize_qk(q, eps);
                    normalize_qk(k, eps);
                }
            }
        }
        if std::env::var("RMI_SSM_DUMP").is_ok() && il == 0 {
            use std::io::Write as _;
            for (nm, buf) in [
                ("q_conv_predelta", &scratch.q_buf[..n_tokens * key_dim]),
                ("k_conv_predelta", &scratch.k_buf2[..n_tokens * key_dim]),
            ] {
                let bytes: Vec<u8> = buf.iter().flat_map(|v| v.to_le_bytes()).collect();
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(format!("rust_{nm}.bin"))
                {
                    let _ = f.write_all(&bytes);
                }
            }
        }
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("q_conv_predelta-{il}"),
                Some(il),
                &[n_tokens, num_k_heads, head_k_dim],
                &scratch.q_buf[..n_tokens * key_dim],
            ));
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("k_conv_predelta-{il}"),
                Some(il),
                &[n_tokens, num_k_heads, head_k_dim],
                &scratch.k_buf2[..n_tokens * key_dim],
            ));
        }

        if std::env::var("RMI_SSM_DUMP").is_ok() && il == 0 {
            let bytes: Vec<u8> = scratch.qkv_buf[..n_tokens * conv_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("rust_conv_silu.bin")
            {
                let _ = f.write_all(&bytes);
            }
        }
        let tc = tc0.elapsed().as_secs_f64();

        let ts0 = std::time::Instant::now();
        let q_scale = if edge0 {
            1.0
        } else {
            1.0 / (head_k_dim as f32).sqrt()
        };
        let ssm_state = &mut scratch.ssm_states[cache_slot];
        for t in 0..n_tokens {
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                parity_trace::report(parity_trace::checkpoint_row(
                    t,
                    &format!("state_predelta-{il}"),
                    Some(il),
                    &[num_v_heads, head_v_dim, head_v_dim],
                    ssm_state,
                ));
            }
            let q_off = t * key_dim;
            let k2_off = t * key_dim;
            let v2_off = t * value_dim;
            for v_h in 0..num_v_heads {
                let gate_val = scratch.alpha_buf[t * num_v_heads + v_h];
                let beta_val = scratch.beta_buf[t * num_v_heads + v_h];
                let state_off = v_h * head_v_dim * head_v_dim;
                // GGUF interleaves value heads; native HF weights repeat each key head.
                let k_h = if repeat_interleave {
                    v_h / (num_v_heads / num_k_heads)
                } else {
                    v_h % num_k_heads
                };
                let decay = gate_val.exp();
                crate::ops::ssm_state_decay(
                    &mut ssm_state[state_off..state_off + head_v_dim * head_v_dim],
                    decay,
                );
                let k_slice = &scratch.k_buf2[k2_off + k_h * head_k_dim..][..head_v_dim];
                let mut sk = [0.0f32; 128];
                crate::ops::ssm_matvec(
                    &ssm_state[state_off..][..head_v_dim * head_v_dim],
                    k_slice,
                    head_v_dim,
                    head_v_dim,
                    &mut sk[..head_v_dim],
                );
                let v_slice = &scratch.v_buf2[v2_off + v_h * head_v_dim..][..head_v_dim];
                let mut d_vec = [0.0f32; 128];
                for d in 0..head_v_dim {
                    d_vec[d] = (v_slice[d] - sk[d]) * beta_val;
                }
                crate::ops::ssm_outer_product_update(
                    &mut ssm_state[state_off..][..head_v_dim * head_v_dim],
                    k_slice,
                    &d_vec[..head_v_dim],
                    head_v_dim,
                );
                let q_slice = &scratch.q_buf[q_off + k_h * head_k_dim..][..head_v_dim];
                let out_off = t * value_dim + v_h * head_v_dim;
                crate::ops::ssm_matvec_scaled(
                    &ssm_state[state_off..][..head_v_dim * head_v_dim],
                    q_slice,
                    head_v_dim,
                    head_v_dim,
                    &mut scratch.attn_out_buf[out_off..out_off + head_v_dim],
                    q_scale,
                );
            }
            #[cfg(test)]
            if CPU_SCAN_FAILURE.get() == Some(t) {
                return Err(format!(
                    "injected Qwen3.5 CPU chunk failure after recurrent row {t}"
                ));
            }
            #[cfg(feature = "parity-trace")]
            if trace_layer {
                parity_trace::report(parity_trace::checkpoint_row(
                    t,
                    &format!("new_state-{il}"),
                    Some(il),
                    &[num_v_heads, head_v_dim, head_v_dim],
                    ssm_state,
                ));
            }
        }

        if std::env::var("RMI_SSM_DUMP").is_ok() && il == 0 {
            let bytes: Vec<u8> = scratch.attn_out_buf[..n_tokens * value_dim]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open("rust_ssm_out.bin")
            {
                let _ = f.write_all(&bytes);
            }
        }
        let tssm = ts0.elapsed().as_secs_f64();
        if matches!(input, RecurrentInput::Reuse) {
            // A rollback only needs the state. The layer's output is not
            // used, and projecting it is the layer's second biggest weight
            // read -- the state update above is all the rollback asks for.
            return Ok(Vec::new());
        }
        let tn0 = std::time::Instant::now();
        for t in 0..n_tokens {
            for h in 0..num_v_heads {
                let off = t * value_dim + h * head_v_dim;
                crate::ops::rms_norm_inplace(
                    &mut scratch.attn_out_buf[off..off + head_v_dim],
                    ssm_norm_w,
                    eps,
                );
            }
            let z_off = t * value_dim;
            if self.config.qwen4.is_some() {
                // Qwen4's one GDN difference from Qwen3.5: a sigmoid output
                // gate instead of the silu gate.
                let gate = &mut scratch.z_buf[z_off..z_off + value_dim];
                sigmoid_inplace(gate);
                for (out, gate) in scratch.attn_out_buf[t * value_dim..t * value_dim + value_dim]
                    .iter_mut()
                    .zip(gate.iter())
                {
                    *out *= gate;
                }
            } else if edge0 {
                silu_mul_inplace(
                    &scratch.z_buf[z_off..z_off + value_dim],
                    &mut scratch.attn_out_buf[t * value_dim..t * value_dim + value_dim],
                );
            } else {
                crate::ops::silu_mul_approx_inplace(
                    &scratch.z_buf[z_off..z_off + value_dim],
                    &mut scratch.attn_out_buf[t * value_dim..t * value_dim + value_dim],
                );
            }
        }
        #[cfg(feature = "parity-trace")]
        if trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("final_output-{il}"),
                Some(il),
                &[n_tokens, num_v_heads, head_v_dim],
                &scratch.attn_out_buf[..n_tokens * value_dim],
            ));
        }

        let tnorm = tn0.elapsed().as_secs_f64();
        let mut result = vec![0.0f32; n_tokens * n_embd];
        let t0 = std::time::Instant::now();
        let output_input = &scratch.attn_out_buf[..n_tokens * value_dim];
        scratch
            .prepared
            .prepare(
                output_input,
                n_tokens,
                value_dim,
                ssm_out.needs_q8_0_activation(),
                ssm_out.uses_q8_k(),
            )
            .expect("validated Qwen3.5 recurrent output shape");
        scratch
            .prepared
            .matmul(ssm_out, output_input, &mut result, pool)
            .expect("validated Qwen3.5 recurrent output shape");
        #[cfg(feature = "parity-trace")]
        if edge0 && trace_layer {
            parity_trace::report(parity_trace::checkpoint_rows(
                &format!("edge0.recurrent_projection-{il}"),
                Some(il),
                &[n_tokens, n_embd],
                &result,
            ));
        }
        let t_out_matmul = t0.elapsed().as_secs_f64();
        if profile {
            eprintln!(
                "  recr[{}]: matmul={:.3}s conv={:.3}s ssm={:.3}s norm={:.3}s out={:.3}s",
                il, t_matmul, tc, tssm, tnorm, t_out_matmul
            );
        }
        Ok(result)
    }

    pub(crate) fn forward_ffn_parallel(
        &self,
        layer: &Qwen35LayerWeights,
        hidden: &[f32],
        n_tokens: usize,
        scratch: &mut super::scratch::Qwen35Scratchpad,
        pool: &ComputePool,
        edge0: bool,
    ) {
        // qwen35moe has no dense FFN: the routed + shared experts replace it.
        let (Some(ffn_gate), Some(ffn_up), Some(ffn_down)) =
            (&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down)
        else {
            return;
        };
        let n_embd = self.config.n_embd;
        let n_ff = self.config.n_ff;
        let q8k_required = ffn_gate.uses_q8_k() || ffn_up.uses_q8_k();
        assert!(
            !q8k_required || n_embd % crate::ops::quant::QK_K == 0,
            "Qwen3.5 FFN input width {n_embd} must be a multiple of {} for K-quant weights",
            crate::ops::quant::QK_K
        );

        let need_q8 = ffn_gate.needs_q8_0_activation() || ffn_up.needs_q8_0_activation();
        scratch
            .prepared
            .prepare(hidden, n_tokens, n_embd, need_q8, q8k_required)
            .expect("validated Qwen3.5 FFN input shape");
        scratch
            .prepared
            .matmul_group(
                hidden,
                [
                    (ffn_gate, &mut scratch.ffn_gate_buf[..n_tokens * n_ff]),
                    (ffn_up, &mut scratch.ffn_up_buf[..n_tokens * n_ff]),
                ],
                pool,
            )
            .expect("validated Qwen3.5 FFN input shape");

        if edge0 {
            silu_mul_inplace(
                &scratch.ffn_gate_buf[..n_tokens * n_ff],
                &mut scratch.ffn_up_buf[..n_tokens * n_ff],
            );
        } else {
            silu_mul_approx_inplace(
                &scratch.ffn_gate_buf[..n_tokens * n_ff],
                &mut scratch.ffn_up_buf[..n_tokens * n_ff],
            );
        }

        let down_input = &scratch.ffn_up_buf[..n_tokens * n_ff];
        scratch
            .prepared
            .prepare(
                down_input,
                n_tokens,
                n_ff,
                ffn_down.needs_q8_0_activation(),
                ffn_down.uses_q8_k(),
            )
            .expect("validated Qwen3.5 FFN output shape");
        scratch
            .prepared
            .matmul(
                ffn_down,
                down_input,
                &mut scratch.buf[..n_tokens * n_embd],
                pool,
            )
            .expect("validated Qwen3.5 FFN output shape");
    }
}

/// Free-function wrapper around `Qwen35Model<'a>` + `Qwen35Session`.
///
/// Mirrors the pattern of `run_forward_logits_llama_with_batch` /
/// `run_forward_logits_lfm2_with_batch` / etc: takes
/// `&dyn TensorSource` and builds a fresh `Qwen35Model` + `Qwen35Session`
/// per call. The model is zero-copy-mmap'd from the source, the
/// session borrows from it for the duration of `forward_logits`,
/// and both are dropped before returning. No model lifetime escapes
/// this function — `JevScorer` / `JevGroupedScorer` for Qwen3.5 just
/// need to keep `source: Arc<dyn TensorSource>` and call this.
///
/// `prompt_tokens` may be empty, in which case the function returns
/// an empty `Vec<f32>` without touching the model.
pub fn run_forward_logits_qwen35_with_batch(
    source: &dyn TensorSource,
    prompt_tokens: &[u32],
    n_threads_arg: usize,
    _kv_format: KvFormat,
    max_context: usize,
    prefill_batch_size: usize,
) -> Result<(Vec<f32>, std::time::Duration), String> {
    if prompt_tokens.is_empty() {
        return Err("Qwen3.5 prompt must contain at least one token".into());
    }
    let t0 = std::time::Instant::now();
    let mut model = crate::models::hybrid::HybridTextModel::from_source(source)
        .map_err(|error| format!("Failed to parse Qwen3.5 model: {error}"))?;
    let n_ctx = model.trunk().config.context_limit().min(max_context);
    let pool = ComputePool::new(n_threads_arg);
    let (positions, _next) =
        crate::models::qwen35::build_qwen35_positions(prompt_tokens, None, &[])
            .map_err(|e| format!("Failed to build Qwen3.5 positions: {e}"))?;
    let mut session = super::session::HybridSession::new_with_prefill_batch_size(
        &mut model,
        n_ctx.min(prompt_tokens.len() + 1),
        prefill_batch_size,
        std::sync::Arc::new(pool),
    )?;
    let logits = session
        .forward_logits(prompt_tokens, &positions)
        .map_err(|e| format!("Qwen3.5 forward_logits failed: {e}"))?;
    Ok((logits, t0.elapsed()))
}

/// Free-function variant of `run_forward_logits_qwen35_with_batch` that
/// returns the 3-class NLI logits from a classifier head
/// (`cls.output.weight` + optional `cls.output.bias`).
///
/// Mirrors the free-fn forward path, but uses `forward_classify` instead
/// of `forward_logits`: prefill the prompt, then read the last non-pad
/// hidden state and project through `cls.output.weight`. Returns an
/// error when the GGUF has no classifier head — callers that gate on
/// `cls_score.is_some()` should fall back to `run_forward_logits_*` if
/// they only optionally support classification.
pub fn run_classify_qwen35_with_batch(
    source: &dyn TensorSource,
    prompt_tokens: &[u32],
    n_threads_arg: usize,
    _kv_format: KvFormat,
    max_context: usize,
    prefill_batch_size: usize,
) -> Result<(Vec<f32>, std::time::Duration), String> {
    if prompt_tokens.is_empty() {
        return Err("Qwen3.5 classify prompt must contain at least one token".into());
    }
    let t0 = std::time::Instant::now();
    let mut model = Qwen35Model::from_source(source)
        .map_err(|error| format!("Failed to parse Qwen3.5 model: {error}"))?;
    if !model.is_classifier() {
        return Err(
            "Qwen3.5 model has no cls.output.weight; not an NLI / cross-encoder checkpoint".into(),
        );
    }
    let n_ctx = model.config.n_ctx.min(max_context);
    let pool = ComputePool::new(n_threads_arg);
    let (positions, _next) =
        crate::models::qwen35::build_qwen35_positions(prompt_tokens, None, &[])
            .map_err(|e| format!("Failed to build Qwen3.5 positions: {e}"))?;
    let mut session = super::session::Qwen35Session::new_with_prefill_batch_size(
        &mut model,
        n_ctx.min(prompt_tokens.len() + 1),
        prefill_batch_size,
        std::sync::Arc::new(pool),
    )?;
    let logits = session
        .forward_classify(prompt_tokens, &positions)
        .map_err(|e| format!("Qwen3.5 forward_classify failed: {e}"))?;
    Ok((logits, t0.elapsed()))
}
