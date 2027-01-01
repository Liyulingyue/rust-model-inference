//! Buffers reused across forward passes for a single Qwen3.5 inference request.
//!
//! Includes:
//! - per-token activation buffers (`x`, `buf`, `normed_buf`)
//! - dense-attention scratch (`q_buf`, `k_buf`, `v_buf`, `score_buf`, ...)
//! - Mamba SSM cross-call state (`conv_states`, `ssm_states`)
//! - shared matmul scratch (`q8k_buf`, `q8_buf`, `scale_buf`, `matmul_out`)
//!
//! All buffers are sized for `max_tokens` (used for the largest per-call
//! token batch) plus `n_ctx` (used for padded attention buffers).

use super::config::Qwen35Config;
use super::qwen4_qsa::QsaCache;
use crate::core::scratchpad::KvCache;
use crate::ops::kernel::PreparedRows;
use crate::ops::quant;

/// The projected rows of one recurrent layer, captured for a rollback.
///
/// The rows are the ones the layer's state update consumes: the projected
/// q/k/v (before the convolution) and the `beta` / `alpha` rows after
/// their activation functions.
#[derive(Default, Clone)]
pub struct RecurrentReplay {
    /// The projected q/k/v rows, `rows * conv_dim` values.
    pub qkv: Vec<f32>,
    /// The `beta` rows after the sigmoid, `rows * num_v_heads` values.
    pub beta: Vec<f32>,
    /// The `alpha` rows after the softplus, `rows * num_v_heads` values.
    pub alpha: Vec<f32>,
}

/// Scratch owned only by the Qwen4 hyper-connection / PLE / QSA graph.
pub struct Qwen4Scratch {
    /// Hyper-connection residual streams, `[tokens, hc, n_embd]`.
    pub hc_res: Vec<f32>,
    /// Grouped RMS-normalised streams, `[tokens, hc, n_embd]`.
    pub hc_norm: Vec<f32>,
    /// Per-stream gate output of the low-rank mixer, `[tokens, hc, n_embd]`.
    pub hc_gate: Vec<f32>,
    /// Per-stream injection weights, `[tokens, hc]`.
    pub hc_inject: Vec<f32>,
    /// The mixed single-stream row, `[tokens, n_embd]`.
    pub hc_mixed: Vec<f32>,
    /// The low-rank + inject output of one mixer, `[tokens, hc_low_rank + hc]`.
    pub hc_down: Vec<f32>,
    /// Gathered PLE n-gram embeddings, `[tokens, ple_total_width]`.
    pub ple_emb: Vec<f32>,
    /// PLE key projection, `[tokens, hc, n_embd]`.
    pub ple_key: Vec<f32>,
    /// PLE value projection, `[tokens, n_embd]`.
    pub ple_value: Vec<f32>,
    /// Normalized PLE query (the hyper-connection stream), `[tokens, hc, n_embd]`.
    pub ple_query: Vec<f32>,
    /// PLE value broadcast across streams before the conv, `[tokens, hc, n_embd]`.
    pub ple_gated: Vec<f32>,
    /// PLE depthwise conv output, `[tokens, hc, n_embd]`.
    pub ple_conv: Vec<f32>,
    /// Causal conv history, `[(ple_conv_kernel - 1) * ple_ngram_size, hc * n_embd]`.
    pub ple_conv_state: Vec<f32>,
    /// Token IDs committed to this session (plus the chunk being evaluated).
    pub ple_tokens: Vec<u32>,
    /// QSA state indexed by trunk layer; backing buffers are allocated on use.
    pub(crate) qsa: Vec<QsaCache>,
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_output: Option<crate::vulkan::qwen4::VulkanOutput>,
    /// The in-layer hyper-connection adapter, when the opt-in asks for it.
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_layers: Option<crate::vulkan::qwen4::VulkanLayers>,
    /// The routed expert adapter, when the opt-in asks for it.
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_moe: Option<crate::vulkan::qwen4::VulkanMoe>,
    /// The attention projection adapter, when the opt-in asks for it.
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_attn: Option<crate::vulkan::qwen4::VulkanAttention>,
    /// The device chain, when the opt-in asks for it.
    ///
    /// The chain owns the mixers, the projections and the experts itself, so
    /// the segment adapters above stay off when it is on: two copies of the
    /// expert table would not fit in the device heap.
    #[cfg(feature = "vulkan")]
    pub(crate) vulkan_chain: Option<crate::vulkan::qwen4_chain::Qwen4DeviceChain>,
    /// The projections of this layer are already in the scratch buffers.
    ///
    /// The device chain projects the layer as part of the layer's head
    /// submission, so the dense attention must not project it again.
    #[cfg(feature = "vulkan")]
    pub(crate) chain_projected: bool,
}

/// Reused buffers for the qwen35moe routed and shared expert batch.
pub(crate) struct Qwen35MoeScratch {
    pub(crate) router_logits: Vec<f32>,
    pub(crate) shared_router_gate: Vec<f32>,
    pub(crate) expert_gate: Vec<f32>,
    pub(crate) expert_up: Vec<f32>,
    pub(crate) expert_down: Vec<f32>,
    pub(crate) shared_gate: Vec<f32>,
    pub(crate) shared_up: Vec<f32>,
    pub(crate) shared_down: Vec<f32>,
    pub(crate) chosen: Vec<usize>,
    pub(crate) scores: Vec<f32>,
    pub(crate) down_prepared: PreparedRows,
    pub(crate) shared_down_prepared: PreparedRows,
}

impl Qwen35MoeScratch {
    pub(crate) fn new(config: &super::config::Qwen35Moe, max_tokens: usize) -> Self {
        let max_expert_rows = max_tokens.saturating_mul(config.n_expert_used);
        Self {
            router_logits: Vec::new(),
            shared_router_gate: Vec::new(),
            expert_gate: Vec::new(),
            expert_up: Vec::new(),
            expert_down: Vec::new(),
            shared_gate: Vec::new(),
            shared_up: Vec::new(),
            shared_down: Vec::new(),
            chosen: Vec::new(),
            scores: Vec::new(),
            down_prepared: PreparedRows::new(
                max_expert_rows,
                config.n_ff_exp.max(config.n_ff_shexp).max(1),
            ),
            shared_down_prepared: PreparedRows::new(max_tokens, config.n_ff_shexp.max(1)),
        }
    }

    fn bytes(&self) -> usize {
        let f32_values = self.router_logits.capacity()
            + self.shared_router_gate.capacity()
            + self.expert_gate.capacity()
            + self.expert_up.capacity()
            + self.expert_down.capacity()
            + self.shared_gate.capacity()
            + self.shared_up.capacity()
            + self.shared_down.capacity()
            + self.scores.capacity();
        f32_values * std::mem::size_of::<f32>()
            + self.chosen.capacity() * std::mem::size_of::<usize>()
            + self.down_prepared.bytes()
            + self.shared_down_prepared.bytes()
    }
}

pub struct Qwen35Scratchpad {
    pub x: Vec<f32>,
    pub buf: Vec<f32>,
    pub normed_buf: Vec<f32>,
    pub q_buf: Vec<f32>,
    pub k_buf: Vec<f32>,
    pub v_buf: Vec<f32>,
    pub k_buf2: Vec<f32>,
    pub v_buf2: Vec<f32>,
    pub qkv_buf: Vec<f32>,
    pub z_buf: Vec<f32>,
    pub beta_buf: Vec<f32>,
    pub alpha_buf: Vec<f32>,
    pub score_buf: Vec<f32>,
    pub attention_value_buf: Vec<f32>,
    pub attn_out_buf: Vec<f32>,
    pub ffn_up_buf: Vec<f32>,
    pub ffn_gate_buf: Vec<f32>,
    pub conv_states: Vec<Vec<f32>>,
    pub ssm_states: Vec<Vec<f32>>,
    /// The projected rows of the recurrent layers, captured during a forward
    /// pass when `capture_recurrent_replay` is set.
    ///
    /// A speculative verification runs the target over the drafted tokens,
    /// and a rejected draft advances the recurrent state. Restoring the
    /// state and replaying only the recurrent layers over the accepted rows
    /// puts the state back where the committed tokens leave it -- without
    /// re-running the whole model.
    ///
    /// What is captured is what the state update consumes and what the
    /// convolution consumes: the projected q/k/v rows (before the
    /// convolution) and the `beta` / `alpha` rows (after their activation
    /// functions). The projections themselves are the biggest weight read
    /// of a recurrent layer, and a rollback that recomputes them pays for
    /// the whole model again just to redo the state.
    pub recurrent_replay: Vec<RecurrentReplay>,
    /// Whether the forward pass captures the recurrent layers' projections.
    pub capture_recurrent_replay: bool,
    /// The logits of every row of the last forward pass, when the forward
    /// projected them all at once.
    ///
    /// The vocabulary matrix is 1.3 GB in Q8_0, so projecting the rows of a
    /// forward pass one at a time reads it once per row. A caller that needs
    /// the logits of several rows -- a speculative verification needs the
    /// target's answer at every drafted position -- asks for them all at
    /// once and reads them from here.
    pub logits_rows: Vec<f32>,
    /// Whether the forward pass should project the logits of every row
    /// instead of only its last one.
    pub collect_all_logits: bool,
    /// A feature-only pass consumes residual streams and the final norm.
    pub(super) hidden_only: bool,
    /// Whether the last forward pass projected every row's logits into
    /// `logits_rows`.
    pub logits_rows_collected: bool,
    /// Which capture slot each layer's input hidden states are copied into
    /// (`None` = not captured).
    ///
    /// The trunk copies the residual stream at the top of a layer's
    /// iteration -- the same rows `llama_get_embeddings_layer_inp` hands
    /// upstream's draft encoder. Two callers read them: a DFlash / DSpark
    /// sidecar, which fuses the hidden states of the layers
    /// `dflash.target_layers` names, and the multi-layer feature extraction
    /// (`features.rs`), which hands a consumer the residual stream at a
    /// chosen layer boundary.
    ///
    /// The slot is the layer's *input*, so the residual stream after
    /// `n` blocks is the capture of layer `n`.
    pub layer_capture_at: Vec<Option<usize>>,
    /// Whether any layer's input is being captured.
    pub layer_capture_active: bool,
    /// The captured input hidden states of one forward chunk,
    /// `[capture slot][token][n_embd]`.
    pub layer_capture_hidden: Vec<f32>,
    pub matmul_out: Vec<f32>,
    pub q8k_buf: Vec<quant::BlockQ8K>,
    pub q8_buf: Vec<u8>,
    pub scale_buf: Vec<f32>,
    pub(crate) prepared: PreparedRows,
    pub(crate) moe: Option<Qwen35MoeScratch>,
    /// Qwen4-only buffers; `None` for every other architecture.
    pub qwen4: Option<Qwen4Scratch>,
}

impl Qwen35Scratchpad {
    pub fn new(config: &Qwen35Config, max_tokens: usize) -> Self {
        let n_embd = config.n_embd;
        let n_head = config.n_head;
        let n_head_kv = config.n_head_kv;
        let n_embd_head = config.n_embd_head();
        let n_ff = config.n_ff;
        let n_layer = config.n_layer_impl();
        let d_inner = config.ssm_d_inner;
        let key_dim = config.key_dim();
        let value_dim = config.value_dim();
        let conv_dim = config.conv_dim();
        let d_conv = config.ssm_d_conv;
        let num_v_heads = config.ssm_dt_rank;
        let head_v_dim = d_inner / num_v_heads;
        let q_dim = n_embd_head * n_head * 2;
        let dense_attn_out_dim = n_embd_head * n_head;
        let max_matmul_input = n_embd.max(n_ff).max(value_dim).max(dense_attn_out_dim).max(
            config
                .qwen4
                .as_ref()
                .map(|params| params.hc.max(if config.n_nextn > 0 { 2 } else { 1 }) * n_embd)
                .unwrap_or(0),
        );
        let qwen4 = config.qwen4.as_ref().map(|params| {
            let hc_dim = params.hc * n_embd;
            let ple_width = params.ple_total_width();
            let conv_hist = params
                .ple_conv_kernel
                .saturating_sub(1)
                .saturating_mul(params.ple_ngram_size)
                * hc_dim;
            Qwen4Scratch {
                hc_res: vec![0.0; max_tokens * hc_dim],
                hc_norm: vec![0.0; max_tokens * hc_dim],
                hc_gate: vec![0.0; max_tokens * hc_dim],
                hc_inject: vec![0.0; max_tokens * params.hc],
                hc_mixed: vec![0.0; max_tokens * n_embd],
                hc_down: vec![0.0; max_tokens * (params.hc_low_rank + params.hc)],
                ple_emb: vec![0.0; max_tokens * ple_width],
                ple_key: vec![0.0; max_tokens * hc_dim],
                ple_value: vec![0.0; max_tokens * n_embd],
                ple_query: vec![0.0; max_tokens * hc_dim],
                ple_gated: vec![0.0; max_tokens * hc_dim],
                ple_conv: vec![0.0; max_tokens * hc_dim],
                ple_conv_state: vec![0.0; conv_hist],
                ple_tokens: Vec::new(),
                qsa: (0..n_layer).map(|_| QsaCache::default()).collect(),
                #[cfg(feature = "vulkan")]
                vulkan_output: None,
                #[cfg(feature = "vulkan")]
                vulkan_layers: None,
                #[cfg(feature = "vulkan")]
                vulkan_moe: None,
                #[cfg(feature = "vulkan")]
                vulkan_attn: None,
                #[cfg(feature = "vulkan")]
                vulkan_chain: None,
                #[cfg(feature = "vulkan")]
                chain_projected: false,
            }
        });
        let moe = config
            .moe
            .as_ref()
            .map(|moe| Qwen35MoeScratch::new(moe, max_tokens));

        Self {
            x: vec![0.0; max_tokens * n_embd],
            buf: vec![0.0; max_tokens * n_embd],
            q_buf: vec![0.0; max_tokens * q_dim.max(key_dim)],
            k_buf: vec![0.0; max_tokens * n_embd_head * n_head_kv],
            v_buf: vec![0.0; max_tokens * n_embd_head * n_head_kv],
            k_buf2: vec![0.0; max_tokens * key_dim],
            v_buf2: vec![0.0; max_tokens * value_dim],
            qkv_buf: vec![0.0; max_tokens * conv_dim],
            z_buf: vec![0.0; max_tokens * value_dim],
            beta_buf: vec![0.0; max_tokens * num_v_heads],
            alpha_buf: vec![0.0; max_tokens * num_v_heads],
            score_buf: vec![0.0; config.n_ctx.div_ceil(256) * 256],
            attention_value_buf: vec![0.0; config.n_ctx.div_ceil(256) * 256],
            attn_out_buf: vec![0.0; max_tokens * dense_attn_out_dim.max(value_dim)],
            ffn_up_buf: vec![0.0; max_tokens * n_ff],
            ffn_gate_buf: vec![0.0; max_tokens * n_ff],
            recurrent_replay: Vec::new(),
            capture_recurrent_replay: false,
            logits_rows: Vec::new(),
            collect_all_logits: false,
            hidden_only: false,
            logits_rows_collected: false,
            layer_capture_at: Vec::new(),
            layer_capture_active: false,
            layer_capture_hidden: Vec::new(),
            conv_states: (0..n_layer).map(|_| vec![0.0; d_conv * conv_dim]).collect(),
            ssm_states: (0..n_layer)
                .map(|_| vec![0.0; num_v_heads * head_v_dim * head_v_dim])
                .collect(),
            matmul_out: vec![
                0.0;
                (2 * n_ff)
                    .max(q_dim + 2 * n_embd_head * n_head_kv)
                    .max(conv_dim)
                    .max(n_embd)
                    .max(config.vocab_size)
            ],
            normed_buf: vec![0.0; max_tokens * n_embd],
            q8k_buf: vec![
                quant::BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16]
                };
                (max_matmul_input + 255) / 256
            ],
            q8_buf: vec![0u8; max_matmul_input],
            scale_buf: vec![0.0; (max_matmul_input + 31) / 32],
            prepared: PreparedRows::new(max_tokens, max_matmul_input),
            moe,
            qwen4,
        }
    }

    pub(crate) fn bytes(&self) -> usize {
        let f32_values = self.x.len()
            + self.buf.len()
            + self.normed_buf.len()
            + self.q_buf.len()
            + self.k_buf.len()
            + self.v_buf.len()
            + self.k_buf2.len()
            + self.v_buf2.len()
            + self.qkv_buf.len()
            + self.z_buf.len()
            + self.beta_buf.len()
            + self.alpha_buf.len()
            + self.score_buf.len()
            + self.attention_value_buf.len()
            + self.attn_out_buf.len()
            + self.ffn_up_buf.len()
            + self.ffn_gate_buf.len()
            + self.matmul_out.len()
            + self.scale_buf.len()
            + self.conv_states.iter().map(Vec::len).sum::<usize>()
            + self.ssm_states.iter().map(Vec::len).sum::<usize>()
            + self
                .recurrent_replay
                .iter()
                .map(|slot| slot.qkv.len() + slot.beta.len() + slot.alpha.len())
                .sum::<usize>();
        f32_values * std::mem::size_of::<f32>()
            + self.q8_buf.len()
            + self.q8k_buf.len() * std::mem::size_of::<quant::BlockQ8K>()
            + self.prepared.bytes()
            + self.moe.as_ref().map_or(0, Qwen35MoeScratch::bytes)
    }
}

// ============================================================================
// KV cache helpers used by the dense attention forward path
// ============================================================================

/// Locate the first zero key row in a cache without explicit positions.
pub(crate) fn kv_cache_pos(cache: &KvCache, il: usize, k_dim: usize, n_layer: usize) -> usize {
    fn scan<T>(
        keys: &[T],
        il: usize,
        width: usize,
        layers: usize,
        zero: impl Fn(&T) -> bool,
    ) -> usize {
        let size = keys.len() / layers;
        keys[il * size..(il + 1) * size]
            .chunks_exact(width)
            .position(|row| row.iter().all(&zero))
            .unwrap_or(size / width)
    }
    match cache {
        KvCache::F16(c) => scan(&c.k, il, k_dim, n_layer, |x| x & 0x7fff == 0),
        KvCache::F32(c) => scan(&c.k, il, k_dim, n_layer, |x| *x == 0.),
    }
}

/// Drop the KV entries at positions `from..to`.
///
/// A speculative verification writes the KV of the drafted tokens before it
/// knows whether the target accepts them. When the acceptance is partial the
/// rejected positions have to become free again, and the free slot of a
/// layer is found by scanning for the first all-zero key row, so zeroing the
/// rows is what frees them.
pub(crate) fn kv_cache_truncate(
    cache: &mut KvCache,
    n_layer: usize,
    k_dim: usize,
    from: usize,
    to: usize,
) {
    fn clear<T: Default + Clone>(
        keys: &mut [T],
        layers: usize,
        width: usize,
        from: usize,
        to: usize,
    ) {
        if layers == 0 || width == 0 {
            return;
        }
        let size = keys.len() / layers;
        let to = to.min(size / width);
        if from < to {
            for layer in keys.chunks_exact_mut(size) {
                layer[from * width..to * width].fill(T::default());
            }
        }
    }
    match cache {
        KvCache::F16(c) => clear(&mut c.k, n_layer, k_dim, from, to),
        KvCache::F32(c) => clear(&mut c.k, n_layer, k_dim, from, to),
    }
}

/// Append `n_tokens` rows of K/V data starting at `pos` for layer `il`.
///
/// V cache is stored in `[layer, kv_head, head_dim, seq]` layout (column-major
/// along `seq`) so the dense-attention value step can read a contiguous slice
/// `v[kv_h, d, 0..capacity]` instead of gathering strided rows.
///
/// Inner stride (`capacity`) is derived from the cache size, not from
/// `cfg.n_ctx`, because callers (see `app/text.rs`) size the cache to
/// `max_seq = (prompt + max_tokens).min(n_ctx)` rather than the full context.
pub(crate) fn kv_cache_store(
    cache: &mut KvCache,
    il: usize,
    n_layer: usize,
    n_head_kv: usize,
    n_embd_head: usize,
    k_data: &[f32],
    v_data: &[f32],
    k_dim: usize,
    v_dim: usize,
    pos: usize,
) {
    if let KvCache::F16(c) = cache {
        let capacity = c.v.len() / n_layer / v_dim;
        let offset = il * capacity * k_dim + pos * k_dim;
        for (dst, &src) in c.k[offset..offset + k_data.len()].iter_mut().zip(k_data) {
            *dst = crate::ops::f32_to_f16(src);
        }
        for (t, row) in v_data.chunks_exact(v_dim).enumerate() {
            for (d, &value) in row.iter().enumerate() {
                c.v[(il * v_dim + d) * capacity + pos + t] = crate::ops::f32_to_f16(value);
            }
        }
        return;
    }
    if let KvCache::F32(c) = cache {
        let k_len = c.k.len() / n_layer;
        let v_len = c.v.len() / n_layer;
        let capacity = v_len / (n_head_kv * n_embd_head);
        let n_tokens = k_data.len() / k_dim;
        let v_col_stride = n_embd_head * capacity;
        let v_layer_base = il * v_len;
        for t in 0..n_tokens {
            let k_dst = il * k_len + (pos + t) * k_dim;
            c.k[k_dst..k_dst + k_dim].copy_from_slice(&k_data[t * k_dim..(t + 1) * k_dim]);
            let token_row = &v_data[t * v_dim..(t + 1) * v_dim];
            let seq_idx = pos + t;
            for kv_h in 0..n_head_kv {
                let kv_base = v_layer_base + kv_h * v_col_stride;
                let src_base = kv_h * n_embd_head;
                for d in 0..n_embd_head {
                    c.v[kv_base + d * capacity + seq_idx] = token_row[src_base + d];
                }
            }
        }
    }
}

#[test]
fn half_dense_kv_stores_position_major_keys_and_transposed_values() {
    let mut cache = KvCache::new_f16(2, 5, 4);
    let k = [1., 2., 3., 4., 5., 6., 7., 8.];
    let v = [-1., -2., -3., -4., -5., -6., -7., -8.];
    kv_cache_store(&mut cache, 1, 2, 2, 2, &k, &v, 4, 4, 0);
    assert_eq!(kv_cache_pos(&cache, 0, 4, 2), 0);
    assert_eq!(kv_cache_pos(&cache, 1, 4, 2), 2);
    let KvCache::F16(half) = &cache else { panic!() };
    assert!(half.k[..20].iter().all(|x| *x == 0));
    assert_eq!(half.k[20..28], k.map(crate::ops::f32_to_f16));
    for (i, &x) in v.iter().enumerate() {
        assert_eq!(half.v[20 + i % 4 * 5 + i / 4], crate::ops::f32_to_f16(x));
    }
    kv_cache_truncate(&mut cache, 2, 4, 1, 5);
    assert_eq!(kv_cache_pos(&cache, 1, 4, 2), 1);
    cache.clear();
    assert_eq!(kv_cache_pos(&cache, 1, 4, 2), 0);
}
