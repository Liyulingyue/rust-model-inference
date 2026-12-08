//! Session buffers specific to Qwen4 HC, PLE and QSA.

use super::config::Qwen4Params;
use super::qsa::QsaCache;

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
    pub(crate) vulkan_output: Option<crate::models::qwen4::device::VulkanOutput>,
}

impl Qwen4Scratch {
    pub(in crate::models) fn append_ple_chunk(&mut self, base: usize, tokens: &[u32]) -> Vec<f32> {
        debug_assert_eq!(self.ple_tokens.len(), base);
        self.ple_tokens.extend_from_slice(tokens);
        self.ple_conv_state.clone()
    }

    pub(in crate::models) fn rollback_ple_chunk(&mut self, base: usize, conv: Vec<f32>) {
        self.ple_tokens.truncate(base);
        self.ple_conv_state = conv;
    }

    #[cfg(feature = "vulkan")]
    pub(in crate::models) fn init_device(
        &mut self,
        policy: crate::compute::ComputePolicy,
        weight: &crate::ops::kernel::Weight<'_>,
    ) {
        self.vulkan_output =
            crate::models::qwen4::device::VulkanOutput::for_session(policy, weight);
    }

    #[cfg(feature = "vulkan")]
    pub(in crate::models) fn preserve_device_from(&mut self, previous: &mut Self) {
        // Uploaded output weights are immutable. The new scratch owns fresh sequence state.
        self.vulkan_output = previous.vulkan_output.take();
    }

    pub(crate) fn new(
        params: &Qwen4Params,
        n_embd: usize,
        n_layer: usize,
        max_tokens: usize,
    ) -> Self {
        let hc_dim = params.hc * n_embd;
        let ple_width = params.ple_total_width();
        let conv_hist = params
            .ple_conv_kernel
            .saturating_sub(1)
            .saturating_mul(params.ple_ngram_size)
            * hc_dim;
        Self {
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
        }
    }
}
