//! F16 matmul kernel implementation.
//!
//! F16 weights use the ggml F16 × F16 dot contract. `forward_prepared`
//! converts the original F32 activation to F16 before computing each row;
//! direct prequantized callers dequantize their Q8 input to F32.
//!
//! Module structure mirrors the BF16 / F32 kernels so x86_64 AVX2+FMA+F16C
//! and aarch64 NEON paths can dispatch transparently.  The three dtypes
//! share one `avx2_matmul_packed!` macro; what stays per dtype is the unpack
//! (F16 is `cvtph`, and it needs the F16C gate), because load/convert is the
//! dtype's own difference.  See `docs/develop/COMPLETED_NOTES.md` §4.41 for
//! why there is deliberately no single "matmul_f32_vs_f32_simd" core on top
//! of it.
//!
//! Forward-path SIMD dispatch: `matmul_f16_vs_f32_avx2` / `..._neon`
//! operate on the F32 input directly (skipping the F32→F16 input
//! pre-conversion).  The ggml-compatible F16×F16 dot fallback
//! (`crate::ops::dot::dot_f16_f16_bytes`) stays for callers that need
//! bit-exact ggml semantics.

use super::Kernel;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx2_q8;
#[cfg(target_arch = "x86_64")]
pub mod avx512;
#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
pub mod neon_q8;
pub mod scalar;

/// F16 matmul kernel: `output = weight × input`, all dequantized to f32.
///
/// `weight` is laid out as `[n_out rows × n_in cols]` of f16 values
/// (2 bytes per element, little-endian), total `n_out * n_in * 2` bytes.
#[derive(Debug, Clone, Copy)]
pub struct F16Kernel<'a> {
    pub weight: &'a [u8],
    activation: ActivationMode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivationMode {
    PreparedF16,
    // Keep the existing use_f32_activation() behavior in the tiled path.
    F32WhenUnbatched,
    F32,
    // Keep the activation in F32 and accumulate a batched projection in the
    // input order. The model asked for it explicitly; the default modes keep
    // their own reduction.
    OrderedF32,
}

impl<'a> F16Kernel<'a> {
    pub fn new(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::PreparedF16,
        }
    }

    /// Keep activations in F32 for both prefill and decode.
    pub(crate) fn with_f32_input(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::F32,
        }
    }

    /// Number of input columns (= n_in) for a given weight size.
    /// `bytes.len() / 2 / n_out = n_in`. Caller knows n_in already.
    #[inline]
    pub fn element_count(&self) -> usize {
        self.weight.len() / 2
    }

    fn forward_f32_rows(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        if forward_f16_dispatch(self.weight, input, output, n_in, n_out, ith, nth) {
            return;
        }
        scalar::forward_f16_rows(self.weight, input, output, n_in, n_out, ith, nth);
    }

    /// ggml-parity path: llama.cpp multiplies an F16 weight by F32
    /// activations with `ggml_vec_dot_f16`, which rounds the activations to
    /// F16 and accumulates the products with the F16 dot's own order. The
    /// default `forward_f32_rows` uses a different vector order, so callers
    /// that compare raw F32 bits against llama.cpp opt in here.
    ///
    /// **Not the default, and no production caller uses it**: the Jina v5
    /// Omni audio tower used to, and measured what the difference is worth
    /// — the aligned projection differs from llama.cpp's by a relative L2 of
    /// 1.6e-3 with a cosine of 0.9999987, which is behaviourally
    /// indistinguishable, so the tower keeps the repository's own arithmetic
    /// (`docs/develop/GGML_PARITY_BOUNDARY.md` has the bill).
    ///
    /// That measurement is a property of **that tower**, not of this
    /// capability: a model whose pinned oracle is bit-exact (gemma4's is —
    /// its own comment says a ~1e-7 drift would show up in the pre-softmax
    /// logits) needs the upstream rounding. So the entry stays, and its
    /// contract is pinned by a test
    /// (`the_f16_ggml_projection_rounds_the_activation_to_f16`), the same
    /// way `sum_sq_centered_f32_ggml` is kept for the same reason.
    fn forward_f32_rows_ggml(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let (start, end) = scalar::row_range(n_out, ith, nth);
        if start >= end {
            return;
        }
        let activations: Vec<u16> = input[..n_in]
            .iter()
            .map(|value| crate::ops::f32_to_f16(*value))
            .collect();
        for row in start..end {
            let weight = &self.weight[row * n_in * 2..(row + 1) * n_in * 2];
            output[row] = crate::ops::dot_f16_f16_bytes_ggml(&activations, weight, n_in);
        }
    }

    pub fn forward_scaled(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        scale: f32,
        input_f16: &mut Vec<u16>,
    ) {
        self.forward_scaled_rows(input, output, n_in, n_out, scale, input_f16, 0, 1);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_scaled_rows(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        scale: f32,
        input_f16: &mut Vec<u16>,
        ith: usize,
        nth: usize,
    ) {
        debug_assert_eq!(self.weight.len(), n_out * n_in * 2);
        debug_assert!(input.len() >= n_in);
        debug_assert!(output.len() >= n_out);
        debug_assert!(scale.is_finite() && scale != 0.0);

        input_f16.resize(n_in, 0);
        if scale == 1.0 {
            crate::ops::f32_slice_to_f16(&input[..n_in], input_f16);
        } else {
            for (converted, &value) in input_f16.iter_mut().zip(&input[..n_in]) {
                *converted = crate::ops::f32_to_f16(value * scale);
            }
        }

        let inverse_scale = scale.recip();
        let start = n_out.saturating_mul(ith) / nth.max(1);
        let end = n_out.saturating_mul(ith.saturating_add(1)) / nth.max(1);
        for row in start..end {
            let row_off = row * n_in * 2;
            output[row] = crate::ops::dot_f16_f16_bytes(
                input_f16.as_slice(),
                &self.weight[row_off..row_off + n_in * 2],
                n_in,
            ) * inverse_scale;
        }
    }
}

fn dequant_q8(input_q8: &[u8], input_scales: &[f32], k: usize) -> f32 {
    input_scales[k / 32] * (input_q8[k] as i8 as f32)
}

impl<'a> Kernel for F16Kernel<'a> {
    fn use_f32_activation(&mut self) {
        if self.activation == ActivationMode::PreparedF16 {
            self.activation = ActivationMode::F32WhenUnbatched;
        }
    }

    fn keeps_f32_activation(&self) -> bool {
        self.activation != ActivationMode::PreparedF16
    }

    /// The model asked for an input-order reduction. F16 weights widen to F32
    /// for the dot, so the ordered mode also keeps the activation in F32
    /// instead of rounding it to F16 once per token.
    fn prefer_ordered_batches(&mut self) {
        self.activation = ActivationMode::OrderedF32;
    }

    fn supports_f16_strict(&self) -> bool {
        true
    }

    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

    /// Row-partitioned scalar F16×F32 matmul for direct prequantized callers.
    fn forward_prequantized(
        &self,
        input_q8: &[u8],
        input_scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        debug_assert_eq!(self.weight.len(), n_out * n_in * 2);
        debug_assert!(
            input_q8.len() >= n_in,
            "F16Kernel::forward_prequantized: input_q8 len {} < n_in {n_in}",
            input_q8.len()
        );
        debug_assert!(
            input_scales.len() >= n_in.div_ceil(32),
            "F16Kernel::forward_prequantized: input_scales len {} < required {}",
            input_scales.len(),
            n_in.div_ceil(32)
        );
        let per_thread = n_out / nth.max(1);
        let start = ith * per_thread;
        let end = if ith + 1 == nth {
            n_out
        } else {
            (ith + 1) * per_thread
        };
        if start >= end {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx2_fma() {
                unsafe {
                    avx2_q8::matmul_f16_vs_q8_avx2(
                        self.weight,
                        input_q8,
                        input_scales,
                        output,
                        n_in,
                        n_out,
                        start,
                        end,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::ops::has_neon() {
                unsafe {
                    neon_q8::matmul_f16_vs_q8_neon(
                        self.weight,
                        input_q8,
                        input_scales,
                        output,
                        n_in,
                        n_out,
                        start,
                        end,
                    );
                }
                return;
            }
        }
        for i in start..end {
            let row = &self.weight[i * n_in * 2..(i + 1) * n_in * 2];
            let mut sum = 0.0f32;
            for k in 0..n_in {
                let bits = u16::from_le_bytes([row[k * 2], row[k * 2 + 1]]);
                sum = crate::ops::f16_to_f32(bits)
                    .mul_add(dequant_q8(input_q8, input_scales, k), sum);
            }
            output[i] = sum;
        }
    }

    /// ggml-parity variant of `forward_prepared`.
    ///
    /// **Not the default, and no production caller uses it** — see
    /// [`F16Kernel::forward_f32_rows_ggml`] for why the entry stays anyway.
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
        if input_f32.len() >= n_in {
            self.forward_f32_rows_ggml(input_f32, output, n_in, n_out, ith, nth);
        } else {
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
    }

    fn forward_prepared(
        &self,
        input_f32: &[f32],
        input_q8: &[u8],
        input_scales: &[f32],
        _q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        if self.keeps_f32_activation() && input_f32.len() >= n_in {
            self.forward_f32_rows(input_f32, output, n_in, n_out, ith, nth);
        } else if input_f32.len() >= n_in {
            self.forward_scaled_rows(
                input_f32,
                output,
                n_in,
                n_out,
                1.0,
                &mut Vec::new(),
                ith,
                nth,
            );
        } else {
            self.forward_prequantized(input_q8, input_scales, output, n_in, n_out, ith, nth);
        }
    }

    /// The shared path keeps F32 activations on supported SIMD hosts. Callers
    /// that require ggml's F16 activation rounding must opt in locally.
    fn forward(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        if matches!(
            self.activation,
            ActivationMode::F32 | ActivationMode::OrderedF32
        ) {
            self.forward_f32_rows(input, output, n_in, n_out, 0, 1);
            return;
        }
        if forward_f16_dispatch(self.weight, input, output, n_in, n_out, 0, 1) {
            return;
        }
        self.forward_scaled(input, output, n_in, n_out, 1.0, &mut Vec::new());
    }

    /// Bit-exact llama.cpp semantics: quantise F32 activations to F16,
    /// then do F16×F16 dot per output row with f64 lane accumulator (cast
    /// back to f32 at the end). Used by parity-oracle paths (FunASR
    /// mtmd-audio embedding) where the last-bit ULP drift of the F16×F32
    /// SIMD path matters. Always opts in when the kernel holds F16
    /// weights.
    fn forward_f16_strict(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        _n_out: usize,
    ) -> bool {
        let mut input_f16: Vec<u16> = input.iter().map(|&v| crate::ops::f32_to_f16(v)).collect();
        for (i, out_i) in output.iter_mut().enumerate() {
            let row = &self.weight[i * n_in * 2..(i + 1) * n_in * 2];
            *out_i = unsafe { dot_f16_f16_strict(row, &mut input_f16) };
        }
        true
    }

    /// Batched rows use the same shared dispatch: F16×F32 SIMD when available,
    /// with the existing F16×F16 fallback elsewhere.
    fn forward_batched(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        let n_tokens = input.len() / n_in;
        debug_assert_eq!(input.len(), n_tokens * n_in);
        debug_assert_eq!(output.len(), n_tokens * n_out);
        // Token-tiled path when available: identical per-(row, token) values,
        // weight rows reused from L1/L2 instead of re-streamed per token.
        if n_tokens >= 2 && self.supports_token_tiled_batching(n_in) {
            self.forward_batched_rows(input, output, n_in, n_out, n_tokens, 0, n_out);
            return;
        }
        for t in 0..n_tokens {
            if forward_f16_dispatch(
                self.weight,
                &input[t * n_in..(t + 1) * n_in],
                &mut output[t * n_out..(t + 1) * n_out],
                n_in,
                n_out,
                0,
                1,
            ) {
                continue;
            }
            self.forward(
                &input[t * n_in..(t + 1) * n_in],
                &mut output[t * n_out..(t + 1) * n_out],
                n_in,
                n_out,
            );
        }
    }

    fn supports_token_tiled_batching(&self, _n_in: usize) -> bool {
        self.activation != ActivationMode::F32
    }

    /// Token-tiled batching that reproduces `forward_scaled_rows(…, 1.0, …)`
    /// per (row, token) exactly: the activation is rounded to f16 once per
    /// token, then the F16×F16 dot runs with the weight row held in L1 across
    /// tokens. `dot_f16_f16_bytes` carries its own SIMD dispatch, so this is
    /// portable. The F16×F32 AVX2 kernel (`matmul_f16_vs_f32_avx2_tiled`) is
    /// NOT used here — it skips the activation f16 rounding and would change
    /// the numbers.
    fn forward_batched_rows(
        &self,
        input: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        n_tokens: usize,
        row_start: usize,
        row_end: usize,
    ) -> bool {
        if !self.supports_token_tiled_batching(n_in) {
            return false;
        }
        if self.activation == ActivationMode::OrderedF32 {
            // The model asked for the input order. The activation stays in F32
            // and the stored F16 weight widens to F32, so the dot matches the
            // reference instead of the F16×F16 contract.
            super::ordered::ordered_batch_f16(
                self.weight,
                input,
                output,
                n_in,
                n_out,
                n_tokens,
                row_start,
                row_end,
            );
            return true;
        }
        let mut input_f16 = vec![0u16; n_tokens * n_in];
        for (token, chunk) in input.chunks_exact(n_in).take(n_tokens).enumerate() {
            crate::ops::f32_slice_to_f16(chunk, &mut input_f16[token * n_in..(token + 1) * n_in]);
        }
        let inverse_scale = 1.0f32.recip();
        for row in row_start..row_end {
            let row_off = row * n_in * 2;
            let weight_row = &self.weight[row_off..row_off + n_in * 2];
            for token in 0..n_tokens {
                output[token * n_out + row] = crate::ops::dot_f16_f16_bytes(
                    &input_f16[token * n_in..(token + 1) * n_in],
                    weight_row,
                    n_in,
                ) * inverse_scale;
            }
        }
        true
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        crate::ops::embedding::embedding_lookup_f16(self.weight, token_id, n_embd, out);
    }
}

/// Dispatch a single-token F16×F32 matmul to the SIMD kernel when available.
///
/// Returns `true` if the SIMD path ran (caller should skip the legacy
/// F16×F16 fallback).  Returns `false` on architectures without a SIMD
/// kernel — caller falls back to `forward_scaled_rows` for bit-exact
/// ggml semantics.
pub(crate) fn forward_f16_dispatch(
    weight: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    n_out: usize,
    ith: usize,
    nth: usize,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if n_in % 16 == 0 && crate::ops::has_avx512_fma() && crate::ops::has_f16c() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    avx512::matmul_f16_vs_f32_avx512(weight, input, my_out, n_in, start, end);
                }
                return true;
            }
        }
        if n_in % 8 == 0 && crate::ops::has_avx2_fma() && crate::ops::has_f16c() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    avx2::matmul_f16_vs_f32_avx2(weight, input, my_out, n_in, start, end);
                }
                return true;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            let (start, end) = scalar::row_range(n_out, ith, nth);
            if end > start {
                let my_out = &mut output[start..end];
                unsafe {
                    neon::matmul_f16_vs_f32_neon(weight, input, my_out, n_in, start, end);
                }
                return true;
            }
        }
    }
    false
}

/// Strict F16×F16 dot product with f64 lane accumulator (bit-exact
/// llama.cpp mtmd-audio embedding path).
///
/// The kernel's `forward()` path uses F16×F32 SIMD (`matmul_f16_vs_f32_*`)
/// which is faster but drifts by a few ULP at the last mantissa bit. This
/// helper matches llama.cpp, which quantises activations to F16 first
/// then does F16×F16 dot in f64 accumulator (f32 intermediate widen on
/// each lane, f64 lane reduce, then f32 cast).
unsafe fn dot_f16_f16_strict(weight: &[u8], input: &[u16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            return unsafe { dot_f16_f16_strict_avx2(weight, input) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { dot_f16_f16_strict_neon(weight, input) };
        }
    }
    let mut sum = 0.0f64;
    let mut i = 0;
    while i < input.len() {
        let bits = u16::from_le_bytes([weight[i * 2], weight[i * 2 + 1]]);
        sum += f64::from(crate::ops::f16_to_f32(bits) * crate::ops::f16_to_f32(input[i]));
        i += 1;
    }
    sum as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn dot_f16_f16_strict_avx2(weight: &[u8], input: &[u16]) -> f32 {
    use std::arch::x86_64::*;

    let mut sums = [_mm256_setzero_pd(); 4];
    let mut i = 0;
    while i + 16 <= input.len() {
        let w_lo = _mm256_cvtph_ps(_mm_loadu_si128(weight.as_ptr().add(i * 2) as *const __m128i));
        let w_hi = _mm256_cvtph_ps(_mm_loadu_si128(
            weight.as_ptr().add(i * 2 + 16) as *const __m128i
        ));
        let x_lo = _mm256_cvtph_ps(_mm_loadu_si128(input.as_ptr().add(i) as *const __m128i));
        let x_hi = _mm256_cvtph_ps(_mm_loadu_si128(input.as_ptr().add(i + 8) as *const __m128i));
        let lo = _mm256_mul_ps(w_lo, x_lo);
        let hi = _mm256_mul_ps(w_hi, x_hi);
        sums[0] = _mm256_add_pd(sums[0], _mm256_cvtps_pd(_mm256_extractf128_ps::<0>(lo)));
        sums[1] = _mm256_add_pd(sums[1], _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(lo)));
        sums[2] = _mm256_add_pd(sums[2], _mm256_cvtps_pd(_mm256_extractf128_ps::<0>(hi)));
        sums[3] = _mm256_add_pd(sums[3], _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(hi)));
        i += 16;
    }
    let mut sum = 0.0f64;
    for lane in sums {
        let hi = _mm256_extractf128_pd::<1>(lane);
        let lo = _mm256_castpd256_pd128(lane);
        let both = _mm_add_pd(lo, hi);
        sum += _mm_cvtsd_f64(both) + _mm_cvtsd_f64(_mm_unpackhi_pd(both, both));
    }
    while i < input.len() {
        let bits = u16::from_le_bytes([weight[i * 2], weight[i * 2 + 1]]);
        sum += f64::from(crate::ops::f16_to_f32(bits) * crate::ops::f16_to_f32(input[i]));
        i += 1;
    }
    _mm_cvtss_f32(_mm_set_ss(sum as f32))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f16_f16_strict_neon(weight: &[u8], input: &[u16]) -> f32 {
    use std::arch::aarch64::*;

    let mut sums = [vdupq_n_f64(0.0); 4];
    let mut i = 0;
    while i + 8 <= input.len() {
        let w = vreinterpretq_f16_u16(vld1q_u16(weight.as_ptr().add(i * 2).cast()));
        let x = vreinterpretq_f16_u16(vld1q_u16(input.as_ptr().add(i)));
        let low = vmulq_f32(vcvt_f32_f16(vget_low_f16(w)), vcvt_f32_f16(vget_low_f16(x)));
        let high = vmulq_f32(
            vcvt_f32_f16(vget_high_f16(w)),
            vcvt_f32_f16(vget_high_f16(x)),
        );
        sums[0] = vaddq_f64(sums[0], vcvt_f64_f32(vget_low_f32(low)));
        sums[1] = vaddq_f64(sums[1], vcvt_f64_f32(vget_high_f32(low)));
        sums[2] = vaddq_f64(sums[2], vcvt_f64_f32(vget_low_f32(high)));
        sums[3] = vaddq_f64(sums[3], vcvt_f64_f32(vget_high_f32(high)));
        i += 8;
    }
    let mut sum = 0.0f64;
    for lane in sums {
        sum += vgetq_lane_f64(lane, 0) + vgetq_lane_f64(lane, 1);
    }
    while i < input.len() {
        let bits = u16::from_le_bytes([weight[i * 2], weight[i * 2 + 1]]);
        sum += f64::from(crate::ops::f16_to_f32(bits) * crate::ops::f16_to_f32(input[i]));
        i += 1;
    }
    sum as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    fn f16_bytes(values: &[f16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for v in values {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        bytes
    }

    /// The ordered mode keeps the activation in F32 and accumulates in the
    /// input order, so a batched F16 projection matches the reference instead
    /// of the F16×F16 contract.
    #[test]
    fn the_ordered_f16_mode_keeps_f32_activations_and_the_input_order() {
        const WIDTH: usize = 16;
        let bytes = f16_bytes(&[f16::ONE; WIDTH]);
        let mut kernel = F16Kernel::new(&bytes);
        assert_eq!(kernel.activation, ActivationMode::PreparedF16);
        kernel.prefer_ordered_batches();
        assert_eq!(kernel.activation, ActivationMode::OrderedF32);
        assert!(kernel.keeps_f32_activation());

        // 1.003 does not survive a round trip to F16, so the ordered mode has
        // to keep the activation in F32 to reach 16.048.
        let input = [[1.003; WIDTH], [1.006; WIDTH]];
        let mut batch = [0.0f32; 2];
        kernel.forward_batched(input.as_flattened(), &mut batch, WIDTH, 1);
        assert!((batch[0] - 16.048).abs() < 1e-4, "batch[0] = {}", batch[0]);
        assert!((batch[1] - 16.096).abs() < 1e-4, "batch[1] = {}", batch[1]);
    }

    #[test]
    fn strict_f16_forward_matches_scalar_reference() {
        for n_in in [16usize, 24, 560] {
            let n_out = 3usize;
            let mut weights = Vec::with_capacity(n_out * n_in);
            for index in 0..n_out * n_in {
                weights.push(f16::from_f32(((index * 37) % 89) as f32 / 16.0 - 2.0));
            }
            let bytes = f16_bytes(&weights);
            let input: Vec<f32> = (0..n_in)
                .map(|index| ((index * 53) % 71) as f32 / 23.0 - 1.5)
                .collect();
            let kernel = F16Kernel::new(&bytes);
            let mut output = vec![0.0f32; n_out];
            assert!(kernel.forward_f16_strict(&input, &mut output, n_in, n_out));
            for row in 0..n_out {
                let mut sum = 0.0f64;
                for col in 0..n_in {
                    let weight = weights[row * n_in + col].to_f32();
                    let activation = f16::from_f32(input[col]).to_f32();
                    sum += f64::from(weight * activation);
                }
                let expected = sum as f32;
                assert!(
                    (output[row] - expected).abs() <= 1e-5 * expected.abs().max(1.0),
                    "n_in={n_in} row={row}: {} != {expected}",
                    output[row]
                );
            }
        }
    }

    #[test]
    #[should_panic]
    fn prepared_f16_rejects_short_activations_before_simd() {
        let bytes = f16_bytes(&[f16::ONE; 32]);
        F16Kernel::new(&bytes).forward_prepared(
            &[1.0; 31],
            &[],
            &[],
            None,
            &mut [0.0],
            32,
            1,
            0,
            1,
        );
    }

    #[test]
    fn prepared_f16_accepts_empty_q8_and_preserves_partitioned_rows() {
        let values: Vec<_> = (0..35)
            .map(|i| f16::from_f32((i as f32 - 17.0) / 8.0))
            .collect();
        let bytes = f16_bytes(&values);
        let input = [
            0.10001, -0.20002, 0.30003, -0.40004, 0.50005, -0.60006, 0.70007,
        ];
        let mut unaligned = vec![0u8];
        unaligned.extend_from_slice(&bytes);
        for bytes in [bytes.as_slice(), &unaligned[1..]] {
            let kernel = F16Kernel::new(bytes);
            let mut output = [f32::NAN; 5];
            kernel.forward_prepared(&input, &[], &[], None, &mut output, 7, 5, 1, 3);
            // Main partitions rows by floor(n_out * ith / nth): rows 1..3.
            assert!(output[..1].iter().chain(&output[3..]).all(|v| v.is_nan()));
            for thread in [0, 2] {
                kernel.forward_prepared(&input, &[], &[], None, &mut output, 7, 5, thread, 3);
            }
            let mut sequential = [0.0; 5];
            kernel.forward_prepared(&input, &[], &[], None, &mut sequential, 7, 5, 0, 1);
            assert_eq!(output.map(f32::to_bits), sequential.map(f32::to_bits));
            for (row, &actual) in output.iter().enumerate() {
                let expected = values[row * 7..(row + 1) * 7]
                    .iter()
                    .zip(input)
                    // Prepared paths round activations to F16.
                    .map(|(w, x)| w.to_f64() * f16::from_f32(x).to_f64())
                    .sum::<f64>() as f32;
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "row {row}: {actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn prepared_f16_can_keep_f32_activations() {
        let weight = f16_bytes(&[f16::ONE; 8]);
        let input = [1.0003f32; 8];
        let mut kernel = F16Kernel::new(&weight);
        let mut rounded = [0.0];
        kernel.forward_prepared(&input, &[], &[], None, &mut rounded, 8, 1, 0, 1);
        assert_eq!(rounded[0], 8.0);

        kernel.use_f32_activation();
        let mut wide = [0.0];
        kernel.forward_prepared(&input, &[], &[], None, &mut wide, 8, 1, 0, 1);
        assert!(wide[0] > 8.002, "F32 activation was rounded to F16");
    }

    #[test]
    fn prepared_f16_can_keep_f32_activations_across_a_batch() {
        use crate::core::thread_pool::ComputePool;
        use crate::ops::kernel::{PreparedRows, Weight};
        use crate::GGMLType;

        let bytes = f16_bytes(&[f16::ONE; 64]);
        let weight = Weight {
            kernel: Box::new(F16Kernel::with_f32_input(&bytes)),
            ggml_type: GGMLType::F16,
            n_in: 32,
            n_out: 2,
        };
        let mut input = [1.0003; 64];
        input[32..].fill(-1.0003);
        let mut prepared = PreparedRows::new(2, 32);
        let mut output = [f32::NAN; 4];
        prepared.prepare(&input, 2, 32, false, false).unwrap();
        prepared
            .matmul(&weight, &input, &mut output, &ComputePool::new(2))
            .unwrap();
        for (actual, expected) in output.iter().zip([32.0096, 32.0096, -32.0096, -32.0096]) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }

    #[test]
    fn f16_kernel_one_row_one_input() {
        // 1x3 weight: [1, 2, 3] (f16)
        let weight = f16_bytes(&[f16::from_f32(1.0), f16::from_f32(2.0), f16::from_f32(3.0)]);
        let input = [1.0f32, 1.0, 1.0];
        let mut output = [0.0f32; 1];

        let kernel = F16Kernel::new(&weight);
        kernel.forward(&input, &mut output, 3, 1);

        assert_eq!(output[0], 6.0);
    }

    #[test]
    fn f16_kernel_weighted_input() {
        // 1x3 weight: [1, 2, 3]
        let weight = f16_bytes(&[f16::from_f32(1.0), f16::from_f32(2.0), f16::from_f32(3.0)]);
        // input = [10, 20, 30] → 1*10 + 2*20 + 3*30 = 140
        let input = [10.0f32, 20.0, 30.0];
        let mut output = [0.0f32; 1];

        let kernel = F16Kernel::new(&weight);
        kernel.forward(&input, &mut output, 3, 1);

        assert_eq!(output[0], 140.0);
    }

    #[test]
    fn f16_kernel_multi_row() {
        // 2x3 weight:
        //   row 0: [1, 2, 3]
        //   row 1: [4, 5, 6]
        let weight = f16_bytes(&[
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::from_f32(3.0),
            f16::from_f32(4.0),
            f16::from_f32(5.0),
            f16::from_f32(6.0),
        ]);
        let input = [1.0f32, 1.0, 1.0];
        let mut output = [0.0f32; 2];

        let kernel = F16Kernel::new(&weight);
        kernel.forward(&input, &mut output, 3, 2);

        assert_eq!(output, [6.0, 15.0]);
    }

    #[test]
    fn f16_kernel_embedding_lookup_decodes_selected_row() {
        let weight = f16_bytes(&[
            f16::from_f32(1.0),
            f16::from_f32(-2.0),
            f16::from_bits(0x0001),
            f16::from_f32(4.0),
            f16::from_f32(5.0),
            f16::from_f32(6.0),
        ]);
        let kernel = F16Kernel::new(&weight);
        let mut output = [0.0f32; 3];

        kernel.embedding_lookup(1, 3, &mut output);

        assert_eq!(output, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn f16_kernel_prepared_path_computes_only_assigned_rows() {
        let weight = f16_bytes(&[
            f16::from_f32(1.0),
            f16::from_f32(1.0),
            f16::from_f32(2.0),
            f16::from_f32(2.0),
            f16::from_f32(3.0),
            f16::from_f32(3.0),
            f16::from_f32(4.0),
            f16::from_f32(4.0),
        ]);
        let kernel = F16Kernel::new(&weight);
        let mut output = [0.0f32; 4];

        kernel.forward_prepared(&[1.0, 2.0], &[], &[], None, &mut output, 2, 4, 1, 2);

        assert_eq!(output, [0.0, 0.0, 9.0, 12.0]);
    }

    #[test]
    fn f16_kernel_batched_default_loop() {
        // 1x2 weight: [2, 3]
        let weight = f16_bytes(&[f16::from_f32(2.0), f16::from_f32(3.0)]);
        // 3 tokens: [1,1], [2,2], [3,3]
        let input = [1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0];
        let mut output = [0.0f32; 3];

        let kernel = F16Kernel::new(&weight);
        kernel.forward_batched(&input, &mut output, 2, 1);

        // [2*1+3*1, 2*2+3*2, 2*3+3*3] = [5, 10, 15]
        assert_eq!(output, [5.0, 10.0, 15.0]);
    }

    #[test]
    fn f16_kernel_forward_keeps_f32_activation_precision_on_simd_hosts() {
        #[cfg(target_arch = "x86_64")]
        if !(crate::ops::has_avx2_fma() && crate::ops::has_f16c()) {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !crate::ops::has_neon() {
            return;
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        return;

        let weight = f16_bytes(&[f16::ONE; 8]);
        let input = [1.0003f32; 8];
        let mut output = [0.0];

        F16Kernel::new(&weight).forward(&input, &mut output, 8, 1);

        assert!(output[0] > 8.002, "F32 activation was rounded to F16");
    }

    /// The ggml-parity projection **rounds the activation to F16 first**,
    /// the way llama.cpp's `ggml_vec_dot_f16` does when the weight is F16 --
    /// and that is the whole difference from the default path.
    ///
    /// The entry has no production caller (the Jina v5 Omni audio tower
    /// measured the alignment to be worth nothing *for that tower*), but a
    /// model whose pinned oracle is bit-exact needs the upstream rounding, so
    /// the capability stays and this test is what pins its contract: the
    /// ggml path's value is the F16-rounded one, the default path's is not.
    #[test]
    fn the_f16_ggml_projection_rounds_the_activation_to_f16() {
        let weight = f16_bytes(&[f16::ONE; 8]);
        // 1.0003 is not representable in F16: it rounds to 1.0 there.
        let input = [1.0003f32; 8];
        let mut ggml_output = [0.0f32];
        let mut default_output = [0.0f32];

        let kernel = F16Kernel::new(&weight);
        kernel.forward_prepared_ggml(&input, &[], &[], None, &mut ggml_output, 8, 1, 0, 1);
        kernel.forward(&input, &mut default_output, 8, 1);

        assert_eq!(
            ggml_output[0].to_bits(),
            8.0f32.to_bits(),
            "the ggml path must round the activation to F16 (8 * 1.0)"
        );
        assert!(
            default_output[0] > 8.002,
            "the default path must keep the F32 activation"
        );
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn f16_kernel_scaled_path_matches_ggml_f16_input_and_native_accumulation() {
        let input = [
            0x3e06_184f,
            0xbe8b_2d10,
            0x3ea0_d97c,
            0xbf13_c468,
            0x3f35_04f3,
            0xbf31_7218,
            0x3ede_5bd9,
            0xbf6a_7cb9,
            0x3e10_d0c3,
            0xbe31_5cac,
            0x3e64_f92e,
            0xbe7a_d3e7,
            0x3e87_7664,
            0xbe90_d0c3,
            0x3ea1_e89b,
            0xbea9_cfaa,
            0x3eb1_5cac,
            0xbeb8_9aaf,
            0x3ebf_92a7,
            0xbec6_4bf8,
            0x3ed3_1a5f,
            0xbedf_2cf6,
            0x3eea_a0bc,
            0xbef5_8bec,
            0x3f02_88ef,
            0xbf09_dc37,
            0x3f10_d0c3,
            0xbf17_739f,
            0x3f1d_cf1b,
            0xbf23_eb84,
            0x3f29_cfaa,
            0xbf2f_8138,
        ]
        .map(f32::from_bits);
        let weight = [
            0xbb80u16, 0x3a80, 0xb980, 0x3880, 0xb700, 0x3500, 0xb200, 0x2c00, 0x2e00, 0xb300,
            0x3580, 0xb780, 0x38c0, 0xb9c0, 0x3ac0, 0xbbc0, 0x3be0, 0xbae0, 0x39e0, 0xb8e0, 0x37c0,
            0xb5c0, 0x3380, 0xaf00, 0xaa00, 0x3180, 0xb4c0, 0x36c0, 0xb860, 0x3960, 0xba60, 0x3b60,
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
        let mut output = [0.0f32; 1];

        F16Kernel::new(&weight).forward_scaled(&input, &mut output, 32, 1, 1.0, &mut Vec::new());

        // `ggml-f16-dot-parity` accumulates the dot in f16 and lands one f16 ulp
        // away; the default accumulates in f32. Both are pinned because both are
        // reachable builds, and the accuracy assertion below keeps the f32 value
        // honest rather than merely self-consistent. TODO-025.
        #[cfg(feature = "ggml-f16-dot-parity")]
        assert_eq!(output[0].to_bits(), 0xbf92_1000);
        #[cfg(not(feature = "ggml-f16-dot-parity"))]
        assert_eq!(output[0].to_bits(), 0xbf92_15e0);
        assert_f32_accumulated(&weight, &input, 1.0, output[0]);
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[test]
    fn f16_kernel_matches_ggml_scaled_input_contract() {
        let input = [
            0xb991_c399,
            0xc1a2_96d4,
            0x4203_f9cb,
            0xb865_c801,
            0x36f0_d07b,
            0x41a2_157e,
            0xc24d_ee89,
            0xbc6d_779b,
            0xc3f9_3823,
            0xbc1e_b9ca,
            0xc460_7c5e,
            0x407a_395e,
            0xbc91_1904,
            0x431a_dfc6,
            0xc311_a020,
            0xbda0_24f9,
            0xbdde_0f85,
            0x39ca_b471,
            0x40ed_3ebd,
            0xbadf_54ca,
            0x39ba_d4a0,
            0x3ab6_787b,
            0xbd77_7bba,
            0x3e59_215e,
            0xc049_06f9,
            0xbbaa_0af4,
            0x3593_848c,
            0x4061_3974,
            0x3e32_c573,
            0x400f_5d18,
            0x3ddc_ecc3,
            0xc39c_faa4,
        ]
        .map(f32::from_bits);
        let weight = [
            0x9853u16, 0x2780, 0xacd2, 0x201f, 0x8cbd, 0x18e2, 0x2917, 0x2edf, 0x9973, 0xb011,
            0x23ca, 0xadfd, 0x9f35, 0x941a, 0xa964, 0x333a, 0x12fe, 0x09b1, 0x8c1d, 0x37ab, 0xae7b,
            0xb14d, 0x0daa, 0x88ee, 0x8c01, 0xa8e9, 0x25b5, 0x87a6, 0x9b59, 0xb411, 0xa8a4, 0x344e,
        ]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
        let mut output = [0.0f32; 1];

        F16Kernel::new(&weight).forward_scaled(
            &input,
            &mut output,
            32,
            1,
            1.0 / 128.0,
            &mut Vec::new(),
        );

        #[cfg(feature = "ggml-f16-dot-parity")]
        assert_eq!(output[0].to_bits(), 0xc2c1_c587);
        #[cfg(not(feature = "ggml-f16-dot-parity"))]
        assert_eq!(output[0].to_bits(), 0xc2c1_c08b);
        assert_f32_accumulated(&weight, &input, 1.0 / 128.0, output[0]);
    }

    /// `forward_scaled_rows` computes `dot(input -> f16, weight) / scale`, so the
    /// exact result is reproducible from the repo's own conversion helpers. On the
    /// default build that dot accumulates in f32 and has to agree with this to f32
    /// rounding; under `ggml-f16-dot-parity` it cannot, and the bound is the f16
    /// accumulation error instead.
    fn assert_f32_accumulated(weight: &[u8], input: &[f32], scale: f32, got: f32) {
        let weights: Vec<u16> = weight
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        let scaled: Vec<u16> = input
            .iter()
            .map(|&value| crate::ops::f32_to_f16(value * scale))
            .collect();
        let reference: f64 = scaled
            .iter()
            .zip(&weights)
            .map(|(&a, &b)| {
                f64::from(crate::ops::f16_to_f32(a)) * f64::from(crate::ops::f16_to_f32(b))
            })
            .sum();
        let reference = reference / f64::from(scale);
        let got = f64::from(got);
        let relative = (got - reference).abs() / reference.abs();
        if cfg!(feature = "ggml-f16-dot-parity") {
            // f16 accumulation over 32 terms: allow the ulp it costs.
            assert!(
                relative < 5e-3,
                "f16-accumulated dot drifted further than expected: got={got} exact={reference} relative={relative}"
            );
        } else {
            assert!(
                relative < 1e-6,
                "FMLAL dot drifted from the exact sum: got={got} exact={reference} relative={relative}"
            );
        }
    }
}
