//! Core matmul kernel trait.
//!
//! Every quantized weight type implements this trait via the dispatch
//! pattern `match self { ... }`. The hot-path entry is `forward_prequantized`,
//! which takes a Q8-prequantized input and a row-partition `[ith, nth)` so
//! the caller can dispatch the call inside a `pool.compute` closure for
//! thread-parallel matmul. Pass `ith=0, nth=1` for the scalar single-token
//! path.
//!
//! Default implementations cover the convenience methods (`forward`,
//! `forward_prepared`, `forward_batched`); K-quant kernels only override
//! `forward_prepared` to use a shared Q8K activation, all other kernels
//! retain the Q8_0 path.

pub trait Kernel: Send + Sync {
    /// Opt in to the scalar reference's activation rounding and reduction order.
    /// Kernels without a separate reference contract retain their normal path.
    fn use_scalar_reference(&mut self) {}

    /// Opt in to keeping F32 activations for F16 weights on the prepared path.
    /// Kernels without an F16 contract retain their normal path.
    fn use_f32_activation(&mut self) {}

    /// Ask the kernel for an input-ordered FMA reduction on batched
    /// projections. Kernels that support it keep the activation in F32 and
    /// accumulate a batch in the input order; single-vector decode keeps the
    /// native dot. The default does nothing, so a kernel that never asks
    /// keeps its own reduction.
    fn prefer_ordered_batches(&mut self) {}

    /// Whether prepared F16 projections keep their input in F32.
    fn keeps_f32_activation(&self) -> bool {
        false
    }

    /// Prepared BF16 kernels may also round activations before their wide dot.
    fn rounds_bf16_input(&self) -> bool {
        false
    }
    /// A repacked Q4_0 projection may retain the source format's Q8_K activations.
    #[cfg(feature = "vulkan")]
    fn q4_0_uses_q8_k_input(&self) -> bool {
        false
    }
    /// Capability query before a strict group can modify any output.
    fn supports_f16_strict(&self) -> bool {
        false
    }

    /// Opt in to synchronous projection offload before entering ComputePool.
    /// A false result requires the caller to recompute the entire output on CPU.
    ///
    /// The pool is the caller's worker pool. A projection that has to
    /// prepare a weight on the host -- the device weight transpose -- spreads
    /// that work over the same pool instead of adding threads of its own.
    #[cfg(feature = "vulkan")]
    fn try_forward_vulkan_rows(
        &self,
        _input: &[f32],
        _output: &mut [f32],
        _n_in: usize,
        _n_out: usize,
        _rows: usize,
        _pool: Option<&crate::core::thread_pool::ComputePool>,
    ) -> bool {
        false
    }

    /// A trellis projection needs its transforms and vocabulary bands as well as the code bytes.
    #[cfg(feature = "vulkan")]
    fn trellis(&self) -> Option<&super::trellis::TrellisWeight<'_>> {
        None
    }

    /// Returns the backing F32 values for model-local native-F32 contracts.
    fn f32_slice(&self) -> Option<&[f32]> {
        None
    }

    /// Returns the backing BF16 bytes for callers that deliberately need a
    /// model-local BF16 execution contract instead of the generic F32-input path.
    fn bf16_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Borrow the stable bytes of weights already stored in their runtime GGML format.
    fn weight_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Bytes for one resident upload. Packed weights may return a temporary
    /// conversion that can be released as soon as the device has copied it.
    #[cfg(feature = "vulkan")]
    fn device_weight_bytes(&self) -> Option<std::borrow::Cow<'_, [u8]>> {
        self.weight_bytes().map(std::borrow::Cow::Borrowed)
    }

    /// Signed, one-based gather indices before a normalized 1024-wide Walsh transform.
    /// Resident projections must apply this map before multiplying by the uploaded weight.
    #[cfg(feature = "vulkan")]
    fn hadamard_input_map(&self) -> Option<&[i32]> {
        None
    }

    /// Opt in to shared-weight row batching with the canonical scalar Q4_0
    /// arithmetic contract. Raw storage access alone does not imply this.
    fn scalar_q4_0_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Opt in to shared-weight row batching with the canonical Q8_0
    /// arithmetic contract.
    ///
    /// The batched kernel computes the same values as the per-row one --
    /// only the weight reads are shared between the activation rows -- so
    /// opting in changes the traffic, not the numbers.
    fn batchable_q8_0_bytes(&self) -> Option<&[u8]> {
        None
    }

    /// Hot-path matmul: pre-quantized Q8_0 input, partitioned by row.
    ///
    /// Each call computes `output[i] = sum_k weight[i, k] * dequant(input_q8[k], input_scales[k/32])`
    /// for `i` in `[ith * per_thread, min((ith + 1) * per_thread, n_out))`.
    fn forward_prequantized(
        &self,
        input_q8: &[u8],
        input_scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    );

    /// Matmul with both the original F32 input and its Q8_0 view available.
    /// K-quant kernels override this to prepare Q8_K activations; all other
    /// kernels retain the existing Q8_0 path.
    ///
    /// `q8_k` lets the caller pass a pre-quantized Q8_K activation (shared
    /// across threads) instead of letting each thread re-quantize internally.
    /// Pass `None` for kernels that don't need it (Q8_0 path) or when the
    /// caller has not pre-quantized.
    fn forward_prepared(
        &self,
        input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let _ = input_f32;
        let _ = q8_k;
        self.forward_prequantized(input_q8, input_scales, output, n_in, n_out, ith, nth);
    }

    /// ggml-parity variant of `forward_prepared`.
    ///
    /// Defaults to the ordinary path. Kernels whose ggml reference kernel
    /// uses a different reduction order (F32, Q8_0) override this so a
    /// model that wants bit-exact oracle parity can opt in without changing
    /// the arithmetic contract for every other model.
    ///
    /// A kernel **without** a ggml variant inherits this default, which is
    /// the repository's own arithmetic -- the name says which entry point
    /// it is, not what every implementation does. A kernel that *has* one
    /// overrides this (the F32, Q8_0 and F16 kernels do): the F16 kernel's
    /// override rounds the activation to F16 the way llama.cpp does, and it
    /// has no production caller -- the Jina v5 Omni audio tower was its
    /// user, and that tower measured the alignment to be worth nothing
    /// (relative L2 1.6e-3, cosine 0.9999987) and went back to the
    /// repository's arithmetic. That measurement is a property of *that
    /// tower*, not of the capability: a model whose pinned oracle is
    /// bit-exact needs the upstream rounding, so the entry stays with its
    /// contract pinned by a test
    /// (`docs/develop/GGML_PARITY_BOUNDARY.md` has the bill).
    fn forward_prepared_ggml(
        &self,
        input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        self.forward_prepared(
            input_f32,
            input_q8,
            input_scales,
            q8_k,
            output,
            n_in,
            n_out,
            ith,
            nth,
        );
    }

    /// Strict F16×F16 single-row matmul: caller passes f32 activations and
    /// receives f32 output. The kernel internally quantises activations to
    /// F16 and accumulates in f64 (matches llama.cpp's mtmd-audio embedding
    /// path bit-exactly). `forward()` is the faster F16×F32 SIMD path which
    /// drifts by a few ULP at the last mantissa bit.
    ///
    /// Default returns `false`: callers fall back to `forward()`. F16 weight
    /// kernels opt in by overriding this to perform the strict dot per row.
    fn forward_f16_strict(
        &self,
        _input: &[f32],
        _output: &mut [f32],
        _n_in: usize,
        _n_out: usize,
    ) -> bool {
        false
    }

    /// Convenience: f32 input, single-thread. Default impl quantizes the
    /// input to Q8_0 and delegates to `forward_prequantized`. Kernels that
    /// have a native f32-input path (e.g. F16) override this.
    fn forward(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        let mut input_q8 = vec![0u8; n_in];
        let mut input_scales = vec![0.0f32; n_in.div_ceil(32)];
        crate::ops::quantize_q8_0_into(input, n_in, &mut input_q8, &mut input_scales);
        self.forward_prepared(
            input,
            &input_q8,
            &input_scales,
            None,
            output,
            n_in,
            n_out,
            0,
            1,
        );
    }

    /// Capability query for [`Kernel::forward_batched_rows`]: true when the
    /// kernel has a token-tiled batched path for this input width. Checked
    /// for the whole projection group before any output is written; a group
    /// with any false member keeps the per-token loop.
    fn supports_token_tiled_batching(&self, _n_in: usize) -> bool {
        false
    }

    /// Opt in to token-tiled batched matmul over f32 activations: the kernel
    /// processes all `n_tokens` rows for its weight-row range
    /// `[row_start, row_end)` in ONE call, reusing each weight row across
    /// tokens (L2 panel blocking) instead of re-streaming the weight matrix
    /// once per token. `input` is token-major `n_tokens × n_in`; `output` is
    /// `n_tokens × n_out`. Unless the kernel was asked for an ordered
    /// reduction, the per-(row, token) values must be bit-identical to the
    /// per-token path — only the loop order changes. An ordered kernel keeps
    /// the input order of the dot on purpose, so its batched values may
    /// differ from the per-token path in the last bits.
    /// Return false for the per-token loop.
    fn forward_batched_rows(
        &self,
        _input: &[f32],
        _output: &mut [f32],
        _n_in: usize,
        _n_out: usize,
        _n_tokens: usize,
        _row_start: usize,
        _row_end: usize,
    ) -> bool {
        false
    }

    /// Batched matmul: `input[n_tokens * n_in] → output[n_tokens * n_out]`.
    /// Default impl quantizes the whole batch up front then loops over tokens.
    fn forward_batched(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        let n_tokens = input.len() / n_in;
        debug_assert_eq!(input.len(), n_tokens * n_in);
        debug_assert_eq!(output.len(), n_tokens * n_out);
        let mut input_q8 = vec![0u8; n_in];
        let mut input_scales = vec![0.0f32; n_in.div_ceil(32)];
        for t in 0..n_tokens {
            crate::ops::quantize_q8_0_into(
                &input[t * n_in..(t + 1) * n_in],
                n_in,
                &mut input_q8,
                &mut input_scales,
            );
            self.forward_prepared(
                &input[t * n_in..(t + 1) * n_in],
                &input_q8,
                &input_scales,
                None,
                &mut output[t * n_out..(t + 1) * n_out],
                n_in,
                n_out,
                0,
                1,
            );
        }
    }

    /// Whether [`embedding_lookup`] is implemented.
    ///
    /// `LinearMode::WeightOnly` and embedding lookups dequantize one row at a
    /// time through that method. Loaders must ask this before selecting the
    /// mode: the default implementation panics, and a model file that asks for
    /// an unsupported format has to fail with an error instead.
    ///
    /// [`embedding_lookup`]: Kernel::embedding_lookup
    fn supports_embedding_lookup(&self) -> bool {
        false
    }

    fn embedding_lookup(&self, _token_id: u32, _n_embd: usize, _out: &mut [f32]) {
        panic!("embedding_lookup not implemented for this kernel type");
    }
}
