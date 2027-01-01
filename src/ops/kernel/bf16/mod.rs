//! BF16 matmul kernel implementation.
//!
//! BF16 weight layout: 2 bytes per element, F32-compatible (upper 16 bits
//! of an F32 representation). Conversion BF16 → F32 is a zero-cost u16→u32
//! shift-and-reinterpret.
//!
//! Module structure:
//! - `scalar.rs` — scalar fallback for both F32-input and Q8-input paths.
//! - `avx2.rs`    — AVX2+FMA SIMD for the F32-input hot path (used by
//!   Qwen3 BF16 inference). Q8-input path remains scalar (rarely hot).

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

// Reduce the four independent F64 lanes, then add the scalar tail.
//
// The lanes are summed as `dot_wide` sums them, and the SIMD wide kernels
// call this too, so the SIMD dispatch stays bit-identical to the scalar
// `dot_wide` fallback. This is *not* the order of `scalar::dot_bf16`: that
// one accumulates every element into a single F64 lane, so the two differ
// in the last bits.
pub(super) fn finish_wide_dot(sums: [f64; 4], weight_tail: &[u8], input_tail: &[f32]) -> f32 {
    let mut sum = sums.iter().sum::<f64>();
    for (w, &x) in weight_tail.chunks_exact(2).zip(input_tail) {
        sum += f64::from(crate::ops::bf16_to_f32(u16::from_le_bytes([w[0], w[1]])) * x);
    }
    sum as f32
}

// Independent lanes allow SIMD widening without a serial F64 reduction.
fn dot_wide(weight: &[u8], input: &[f32]) -> f32 {
    let mut sums = [0.0f64; 4];
    let mut chunks = input.chunks_exact(4);
    for (w, x) in weight.chunks_exact(8).zip(&mut chunks) {
        for lane in 0..4 {
            let bits = u16::from_le_bytes([w[2 * lane], w[2 * lane + 1]]);
            sums[lane] += f64::from(crate::ops::bf16_to_f32(bits) * x[lane]);
        }
    }
    let full = input.len() - chunks.remainder().len();
    finish_wide_dot(sums, &weight[full * 2..], chunks.remainder())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActivationMode {
    F32,
    OrderedF32,
    RoundedBf16,
    RoundedBf16Wide,
    ScalarReference,
}

#[derive(Debug, Clone, Copy)]
pub struct BF16Kernel<'a> {
    pub weight: &'a [u8],
    activation: ActivationMode,
}

impl<'a> BF16Kernel<'a> {
    pub fn new(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::F32,
        }
    }

    /// Round both operands to BF16 and accumulate in F64. This keeps small
    /// residuals through cancellation before the next activation rounding.
    pub(crate) fn with_wide_accumulation(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::RoundedBf16Wide,
        }
    }

    /// Whether the projection accumulates in the four independent F64 lanes.
    ///
    /// The wide path sums the products in F64, the plain one in F32, and
    /// the two disagree in the last bits. A caller that has to pick one
    /// contract per model asks for it here.
    pub(crate) fn wide_accumulation(&self) -> bool {
        self.activation == ActivationMode::RoundedBf16Wide
    }

    /// Round activations to BF16 before the normal projection dispatch.
    pub(crate) fn with_rounded_input(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::RoundedBf16,
        }
    }

    /// Use the scalar llama.cpp BF16 activation and accumulation contract.
    ///
    /// A model whose weights are BF16 can need either contract: the default
    /// one keeps the activations in F32, this one pins them to BF16 the way
    /// llama.cpp does. The trunks that need it (qwen35, qwen3, dflash,
    /// ERNIE-Image) swap the kernel in right after the weight is loaded, so
    /// the constructor is public: the contract is a property of the model,
    /// and a caller outside this crate has to be able to ask for it.
    pub fn with_bf16_input(weight: &'a [u8]) -> Self {
        Self {
            weight,
            activation: ActivationMode::ScalarReference,
        }
    }

    pub fn element_count(&self) -> usize {
        self.weight.len() / 2
    }
    pub(crate) fn row_range(n_out: usize, ith: usize, nth: usize) -> (usize, usize) {
        let nth = nth.max(1);
        let start = n_out.saturating_mul(ith) / nth;
        let end = n_out.saturating_mul(ith.saturating_add(1)) / nth;
        (start, end)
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
        if self.activation == ActivationMode::ScalarReference {
            // ponytail: per-worker scratch; share prepared BF16 input if conversion becomes costly.
            let rounded: Vec<u8> = input[..n_in]
                .iter()
                .flat_map(|&x| crate::ops::f32_to_bf16(x).to_le_bytes())
                .collect();
            let (start, end) = Self::row_range(n_out, ith, nth);
            for row in start..end {
                output[row] =
                    scalar::dot_bf16(&self.weight[row * n_in * 2..(row + 1) * n_in * 2], &rounded);
            }
            return;
        }
        let mut rounded;
        let input = if self.rounds_bf16_input() {
            rounded = input[..n_in].to_vec();
            crate::ops::bf16_round_inplace(&mut rounded);
            &rounded[..]
        } else {
            input
        };
        if self.activation == ActivationMode::RoundedBf16Wide {
            let (start, end) = Self::row_range(n_out, ith, nth);
            if start >= end {
                return;
            }
            #[cfg(target_arch = "x86_64")]
            {
                if crate::ops::has_avx2_fma() {
                    unsafe {
                        avx2::matmul_bf16_vs_f32_avx2_wide(
                            self.weight,
                            input,
                            &mut output[start..end],
                            n_in,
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
                        neon::matmul_bf16_vs_f32_neon_wide(
                            self.weight,
                            input,
                            &mut output[start..end],
                            n_in,
                            start,
                            end,
                        );
                    }
                    return;
                }
            }
            for row in start..end {
                let weight = &self.weight[row * n_in * 2..(row + 1) * n_in * 2];
                output[row] = dot_wide(weight, input);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if n_in % 16 == 0 && crate::ops::has_avx512_fma() && crate::ops::has_avx512bw() {
                let (start, end) = Self::row_range(n_out, ith, nth);
                if end > start {
                    let my_out = &mut output[start..end];
                    unsafe {
                        avx512::matmul_bf16_vs_f32_avx512(
                            self.weight,
                            input,
                            my_out,
                            n_in,
                            start,
                            end,
                        );
                        return;
                    }
                }
            }
            if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
                let (start, end) = Self::row_range(n_out, ith, nth);
                if end > start {
                    let my_out = &mut output[start..end];
                    unsafe {
                        avx2::matmul_bf16_vs_f32_avx2(self.weight, input, my_out, n_in, start, end);
                        return;
                    }
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::ops::has_neon() {
                let (start, end) = Self::row_range(n_out, ith, nth);
                if end > start {
                    let my_out = &mut output[start..end];
                    unsafe {
                        neon::matmul_bf16_vs_f32_neon(self.weight, input, my_out, n_in, start, end);
                    }
                    return;
                }
            }
        }
        // Fallback when `n_in` is not a multiple of 8 (e.g. FFN_down with
        // n_in=3420 in Qwen2.5-Omni). The packed SIMD kernels require
        // `n_in % 8 == 0`; for the tail we use a per-row SIMD dot product
        // that handles arbitrary `n` (8 lanes per AVX2 iteration via
        // PMOVZX + SHL + FMA, scalar tail).
        let (start, end) = Self::row_range(n_out, ith, nth);
        for row in start..end {
            let row_off = row * n_in * 2;
            output[row] = crate::ops::dot_bf16_f32(
                &input[..n_in],
                &self.weight[row_off..row_off + n_in * 2],
                n_in,
            );
        }
    }

    fn forward_q8_rows(
        &self,
        input_q8: &[u8],
        input_scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let (start, end) = Self::row_range(n_out, ith, nth);
        if end <= start {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx2_fma() {
                unsafe {
                    avx2_q8::matmul_bf16_vs_q8_avx2(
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
                    neon_q8::matmul_bf16_vs_q8_neon(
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
        scalar::forward_q8_rows_scalar(
            self.weight,
            input_q8,
            input_scales,
            output,
            n_in,
            n_out,
            ith,
            nth,
        );
    }
}

/// Row-range dispatch for a BF16 weight matrix against an F32 input row.
///
/// Mirrors `q8_0::dispatch::matmul_q8_0_quantized_range`: the architecture
/// choice lives here so callers never sniff `target_arch`. Falls back to a
/// per-row NEON/AVX2 dot product when `n_in` is not a multiple of 8, which the
/// packed kernels require.
pub fn matmul_bf16_vs_f32_range(
    weight: &[u8],
    input: &[f32],
    output: &mut [f32],
    n_in: usize,
    row_start: usize,
    row_end: usize,
) {
    if row_end <= row_start {
        return;
    }
    debug_assert_eq!(output.len(), row_end - row_start);
    debug_assert!(input.len() >= n_in);
    let out = &mut output[row_start..row_end];
    #[cfg(target_arch = "x86_64")]
    {
        if n_in % 16 == 0 && crate::ops::has_avx512_fma() && crate::ops::has_avx512bw() {
            unsafe {
                avx512::matmul_bf16_vs_f32_avx512(weight, input, out, n_in, row_start, row_end);
            }
            return;
        }
        if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
            unsafe {
                avx2::matmul_bf16_vs_f32_avx2(weight, input, out, n_in, row_start, row_end);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if crate::ops::has_neon() {
            unsafe {
                neon::matmul_bf16_vs_f32_neon(weight, input, out, n_in, row_start, row_end);
            }
            return;
        }
    }
    for (out_idx, row) in (row_start..row_end).enumerate() {
        let row_off = row * n_in * 2;
        out[out_idx] =
            crate::ops::dot_bf16_f32(&input[..n_in], &weight[row_off..row_off + n_in * 2], n_in);
    }
}

impl<'a> Kernel for BF16Kernel<'a> {
    fn use_scalar_reference(&mut self) {
        self.activation = ActivationMode::ScalarReference;
    }

    fn rounds_bf16_input(&self) -> bool {
        matches!(
            self.activation,
            ActivationMode::RoundedBf16
                | ActivationMode::RoundedBf16Wide
                | ActivationMode::ScalarReference
        )
    }

    fn prefer_ordered_batches(&mut self) {
        if self.activation == ActivationMode::F32 {
            self.activation = ActivationMode::OrderedF32;
        }
    }
    fn bf16_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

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
        debug_assert!(input_q8.len() >= n_in);
        debug_assert!(input_scales.len() >= n_in.div_ceil(32));
        debug_assert!(self.weight.len() >= n_in * n_out * 2);
        self.forward_q8_rows(input_q8, input_scales, output, n_in, n_out, ith, nth);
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
        if input_f32.len() >= n_in {
            self.forward_f32_rows(&input_f32[..n_in], output, n_in, n_out, ith, nth);
        } else {
            self.forward_prequantized(input_q8, input_scales, output, n_in, n_out, ith, nth);
        }
    }

    fn forward(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        self.forward_f32_rows(&input[..n_in], output, n_in, n_out, 0, 1);
    }

    fn forward_batched(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        let n_tokens = input.len() / n_in;
        debug_assert_eq!(input.len(), n_tokens * n_in);
        debug_assert_eq!(output.len(), n_tokens * n_out);
        // Reuse weight rows across tokens. OrderedF32 explicitly requests
        // input-order accumulation for batches, independent of the SIMD dot.
        if n_tokens >= 2 && self.supports_token_tiled_batching(n_in) {
            self.forward_batched_rows(input, output, n_in, n_out, n_tokens, 0, n_out);
            return;
        }
        for token in 0..n_tokens {
            self.forward(
                &input[token * n_in..(token + 1) * n_in],
                &mut output[token * n_out..(token + 1) * n_out],
                n_in,
                n_out,
            );
        }
    }

    fn supports_token_tiled_batching(&self, n_in: usize) -> bool {
        if self.rounds_bf16_input() {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx512_fma() && crate::ops::has_avx512bw() && n_in % 16 == 0 {
                return true;
            }
            if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
                return true;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() {
            return true;
        }
        false
    }

    /// Token-tiled batching for the standard f32-input path: the AVX-512
    /// (zmm) kernel when `n_in % 16 == 0`, otherwise the AVX2 kernel. The
    /// BF16 activation modes round inputs in the per-token path.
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
        if self.rounds_bf16_input() {
            return false;
        }
        if self.activation == ActivationMode::OrderedF32
            && n_tokens >= 2
            && self.supports_token_tiled_batching(n_in)
        {
            super::ordered::ordered_batch_bf16(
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
        #[cfg(target_arch = "x86_64")]
        {
            if n_in % 16 == 0 && crate::ops::has_avx512_fma() && crate::ops::has_avx512bw() {
                unsafe {
                    avx512::matmul_bf16_vs_f32_avx512_tiled(
                        self.weight,
                        input,
                        output,
                        n_in,
                        n_out,
                        n_tokens,
                        row_start,
                        row_end,
                    );
                }
                return true;
            }
            if n_in % 8 == 0 && crate::ops::has_avx2_fma() {
                unsafe {
                    avx2::matmul_bf16_vs_f32_avx2_tiled(
                        self.weight,
                        input,
                        output,
                        n_in,
                        n_out,
                        n_tokens,
                        row_start,
                        row_end,
                    );
                }
                return true;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() {
            unsafe {
                neon::matmul_bf16_vs_f32_neon_batched(
                    self.weight,
                    input,
                    output,
                    n_in,
                    n_out,
                    n_tokens,
                    row_start,
                    row_end,
                );
            }
            return true;
        }
        false
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        crate::ops::embedding::embedding_lookup_bf16(self.weight, token_id, n_embd, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| crate::ops::f32_to_bf16(value).to_le_bytes())
            .collect()
    }

    #[test]
    fn bf16_kernel_f32_matmul() {
        let weight = bf16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let kernel = BF16Kernel::new(&weight);
        let mut output = [0.0f32; 2];
        kernel.forward(&[1.0, 2.0, 3.0], &mut output, 3, 2);
        assert_eq!(output, [14.0, 32.0]);
    }

    #[test]
    fn wide_bf16_keeps_small_terms_across_cancellation_and_tails() {
        let weight = bf16_bytes(&[1.0; 9]);
        let kernel = BF16Kernel::with_wide_accumulation(&weight);
        let mut output = [0.0];
        let input = [1e8, 0., 0., 0., 1.003, 0., 0., 0., -1e8];
        kernel.forward(&input, &mut output, input.len(), 1);
        assert!((output[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn wide_bf16_simd_dispatch_matches_scalar_dot_wide() {
        for width in [4usize, 8, 16, 33, 64, 1152] {
            let rows = 3;
            let values: Vec<f32> = (0..rows * width)
                .map(|index| (((index * 13 + 5) % 97) as f32 - 48.0) * 0.021)
                .collect();
            let weight = bf16_bytes(&values);
            let input: Vec<f32> = (0..width)
                .map(|index| (((index * 7 + 3) % 89) as f32 - 44.0) * 0.017)
                .collect();
            let mut rounded = input.clone();
            crate::ops::bf16_round_inplace(&mut rounded);
            let kernel = BF16Kernel::with_wide_accumulation(&weight);
            let mut actual = vec![0.0f32; rows];
            kernel.forward(&input, &mut actual, width, rows);
            for row in 0..rows {
                let expected = dot_wide(&weight[row * width * 2..(row + 1) * width * 2], &rounded);
                assert_eq!(
                    actual[row].to_bits(),
                    expected.to_bits(),
                    "width={width} row={row}"
                );
            }
            let mut partitioned = vec![0.0f32; rows];
            kernel.forward_f32_rows(&input, &mut partitioned, width, rows, 1, 2);
            let (start, end) = BF16Kernel::row_range(rows, 1, 2);
            for row in start..end {
                assert_eq!(
                    partitioned[row].to_bits(),
                    actual[row].to_bits(),
                    "partitioned width={width} row={row}"
                );
            }
        }
    }

    #[test]
    #[ignore = "manual BF16 wide-accumulation benchmark"]
    fn wide_bf16_benchmark() {
        for (rows, width, iterations) in [
            (2304usize, 2304usize, 8usize),
            (2304, 256, 64),
            (512, 512, 64),
        ] {
            let values: Vec<f32> = (0..rows * width)
                .map(|index| ((index % 251) as f32 - 125.0) * 0.01)
                .collect();
            let weight = bf16_bytes(&values);
            let mut input: Vec<f32> = (0..width)
                .map(|index| ((index % 199) as f32 - 99.0) * 0.01)
                .collect();
            crate::ops::bf16_round_inplace(&mut input);
            let kernel = BF16Kernel::with_wide_accumulation(&weight);
            let mut output = vec![0.0f32; rows];
            kernel.forward(&input, &mut output, width, rows);
            let start = std::time::Instant::now();
            for _ in 0..iterations {
                kernel.forward(&input, &mut output, width, rows);
            }
            let simd = start.elapsed();
            std::hint::black_box(&output);

            let start = std::time::Instant::now();
            for _ in 0..iterations {
                for (row, slot) in output.iter_mut().enumerate() {
                    *slot = dot_wide(&weight[row * width * 2..(row + 1) * width * 2], &input);
                }
            }
            let scalar = start.elapsed();
            std::hint::black_box(&output);
            println!(
                "wide_bf16 rows={rows} width={width} iterations={iterations}: \
                 simd={simd:?} scalar={scalar:?} speedup={:.2}x",
                scalar.as_secs_f64() / simd.as_secs_f64()
            );
        }
    }

    #[test]
    fn bf16_kernel_rounds_input_for_single_and_batched_projection() {
        const WIDTH: usize = 16;
        let weight = bf16_bytes(&[1.0; WIDTH]);
        let kernel = BF16Kernel::with_rounded_input(&weight);
        let input = [[1.003; WIDTH], [1.006; WIDTH]];

        let mut single = [0.0f32];
        kernel.forward_prepared(&input[0], &[], &[], None, &mut single, WIDTH, 1, 0, 1);
        assert!((single[0] - 16.0).abs() < 1e-6);

        let mut batch = [0.0f32; 2];
        kernel.forward_batched(input.as_flattened(), &mut batch, WIDTH, 1);
        assert!((batch[0] - 16.0).abs() < 1e-6);
        assert!((batch[1] - 16.125).abs() < 1e-6);
        assert!(kernel.rounds_bf16_input());
    }

    #[test]
    fn ordering_is_opt_in_and_does_not_override_input_rounding() {
        let data = [0; 64];
        let mut kernel = BF16Kernel::new(&data);
        assert_eq!(kernel.activation, ActivationMode::F32);
        kernel.prefer_ordered_batches();
        assert_eq!(kernel.activation, ActivationMode::OrderedF32);
        assert!(!kernel.rounds_bf16_input());
        for mut other in [
            BF16Kernel::with_rounded_input(&data),
            BF16Kernel::with_bf16_input(&data),
        ] {
            other.prefer_ordered_batches();
            assert!(other.rounds_bf16_input());
        }
    }

    #[test]
    fn bf16_kernel_thread_partition_uses_absolute_rows() {
        let weight = bf16_bytes(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0]);
        let kernel = BF16Kernel::new(&weight);
        let input = [1.0f32; 3];
        let mut output = [0.0f32; 4];
        kernel.forward_prepared(&input, &[], &[], None, &mut output, 3, 4, 0, 2);
        assert_eq!(output, [3.0, 6.0, 0.0, 0.0]);
        output.fill(0.0);
        kernel.forward_prepared(&input, &[], &[], None, &mut output, 3, 4, 1, 2);
        assert_eq!(output, [0.0, 0.0, 9.0, 12.0]);
    }

    #[test]
    fn bf16_kernel_embedding_lookup() {
        let weight = bf16_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let kernel = BF16Kernel::new(&weight);
        let mut output = [0.0f32; 3];
        kernel.embedding_lookup(1, 3, &mut output);
        assert_eq!(output, [4.0, 5.0, 6.0]);
    }

    #[test]
    fn bf16_kernel_q8_matmul() {
        let weight = bf16_bytes(&[1.0, 2.0, 3.0]);
        let kernel = BF16Kernel::new(&weight);
        let mut input = [0.0f32; 32];
        input[0] = 1.0;
        input[1] = 2.0;
        input[2] = 3.0;
        let mut input_q8 = vec![0u8; 32];
        let mut input_scales = [0.0f32; 1];
        crate::ops::quantize_q8_0_into(&input, 32, &mut input_q8, &mut input_scales);
        let mut output = [0.0f32; 1];
        kernel.forward_prequantized(&input_q8, &input_scales, &mut output, 3, 1, 0, 1);
        assert!(output[0].is_finite());
        assert!(output[0] > 0.0);
    }

    #[test]
    fn bf16_kernel_batched_rows_respects_row_range() {
        // Mirrors the shared dispatcher (src/ops/kernel/mod.rs): each pool
        // worker calls forward_batched_rows with a DISJOINT row range over a
        // full-size output buffer. A kernel that writes rows outside
        // [row_start, row_end) races with the worker that owns them
        // (docs/develop/PARALLEL_MATMUL_SAFETY.md §4).
        let n_tokens = 4;
        // The tiled kernels need `n_in` a multiple of eight (AVX2) or sixteen
        // (AVX-512). Thirteen fell back to the per-token path, so
        // `forward_batched_rows` returned false and the row-range assertions
        // below never ran.
        let n_in = 16;
        let n_out = 3;
        let weight = bf16_bytes(
            &(0..n_in * n_out)
                .map(|index| (((index * 17 + 11) % 101) as f32 - 50.0) * 0.013)
                .collect::<Vec<_>>(),
        );
        let input: Vec<f32> = (0..n_tokens * n_in)
            .map(|index| (((index * 29 + 7) % 73) as f32 - 36.0) * 0.017)
            .collect();
        let kernel = BF16Kernel::new(&weight);
        if !kernel.supports_token_tiled_batching(n_in) {
            // No SIMD path on this host, so there is no tiled kernel whose
            // row range could be checked.
            return;
        }
        let mut output = vec![0.0f32; n_tokens * n_out];
        let mut expected = vec![0.0f32; n_tokens * n_out];
        for token in 0..n_tokens {
            kernel.forward(
                &input[token * n_in..(token + 1) * n_in],
                &mut expected[token * n_out..(token + 1) * n_out],
                n_in,
                n_out,
            );
        }

        let handled = kernel.forward_batched_rows(&input, &mut output, n_in, n_out, n_tokens, 0, 2);
        assert!(handled, "kernel must opt in to the tiled path");

        for token in 0..n_tokens {
            // Rows inside [0, 2) carry the correct values…
            assert_eq!(
                output[token * n_out..token * n_out + 2],
                expected[token * n_out..token * n_out + 2],
                "token {token}: in-range rows are wrong"
            );
            // …and rows outside [0, 2) belong to another worker: untouched.
            assert_eq!(
                output[token * n_out + 2],
                0.0,
                "row 2 outside [0,2) was written by a [0,2) range call"
            );
        }
    }

    #[test]
    fn bf16_kernel_batched_matches_single_rows() {
        // n_tokens 2..9 covers the tail groups of the 4-token tiling
        // (group_len < 4) alongside the full groups.
        for &n_tokens in &[2usize, 3, 4, 5, 6, 7, 8, 9] {
            let n_in = 13;
            let n_out = 3;
            let weight = bf16_bytes(
                &(0..n_in * n_out)
                    .map(|index| (((index * 17 + 11) % 101) as f32 - 50.0) * 0.013)
                    .collect::<Vec<_>>(),
            );
            let input: Vec<f32> = (0..n_tokens * n_in)
                .map(|index| (((index * 29 + 7) % 73) as f32 - 36.0) * 0.017)
                .collect();
            let kernel = BF16Kernel::new(&weight);
            let mut actual = vec![0.0f32; n_tokens * n_out];
            let mut expected = vec![0.0f32; n_tokens * n_out];

            kernel.forward_batched(&input, &mut actual, n_in, n_out);
            for token in 0..n_tokens {
                kernel.forward(
                    &input[token * n_in..(token + 1) * n_in],
                    &mut expected[token * n_out..(token + 1) * n_out],
                    n_in,
                    n_out,
                );
            }

            assert_eq!(actual, expected, "n_tokens={n_tokens}");
        }
    }
}
