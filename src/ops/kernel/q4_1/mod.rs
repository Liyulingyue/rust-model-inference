//! Q4_1 block matmul kernel implementation.
//!
//! Q4_1 uses 32-element blocks with 20-byte layout
//! (2-byte F16 scale + 2-byte F16 min + 16-byte nibbles).
//!
//! Module structure:
//! - `scalar.rs` — scalar fallback (`matmul_q4_1_scalar_range`)
//! - `avx2.rs`    — AVX2 SIMD kernel (mirrors `q4_0::avx2` strategy)
//! - `neon.rs`    — ARMv8.4-A dot-product fast path (aarch64)

use super::Kernel;
#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod scalar;

pub use scalar::matmul_q4_1_scalar_range;

#[derive(Debug, Clone, Copy)]
pub struct Q4_1Kernel<'a> {
    pub weight: &'a [u8],
}

impl<'a> Q4_1Kernel<'a> {
    pub const BLOCK_ELEMENTS: usize = 32;
    pub const BLOCK_BYTES: usize = 20;

    pub fn new(data: &'a [u8], _n_in: usize, _n_out: usize) -> Self {
        Self { weight: data }
    }
}

impl<'a> Kernel for Q4_1Kernel<'a> {
    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        crate::ops::embedding::embedding_lookup_q4_1(self.weight, token_id, n_embd, out);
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
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx2_fma() {
                let per_thread = (n_out + nth - 1) / nth;
                let my_start = ith * per_thread;
                let my_end = (my_start + per_thread).min(n_out);
                if my_start >= my_end {
                    return;
                }
                let my_out = &mut output[my_start..my_end];
                unsafe {
                    avx2::matmul_q4_1_vs_q8_0_avx2(
                        self.weight,
                        input_q8,
                        input_scales,
                        None,
                        my_out,
                        n_in,
                        my_start,
                        my_end,
                    );
                    return;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let per_thread = (n_out + nth - 1) / nth;
            let my_start = ith * per_thread;
            let my_end = (my_start + per_thread).min(n_out);
            if my_start < my_end {
                unsafe {
                    neon::matmul_q4_1_vs_q8_0_neon(
                        self.weight,
                        input_q8,
                        input_scales,
                        None,
                        &mut output[my_start..my_end],
                        n_in,
                        my_start,
                        my_end,
                    );
                }
                return;
            }
        }
        matmul_q4_1_scalar_range(
            self.weight,
            input_q8,
            input_scales,
            None,
            output,
            n_in,
            n_out,
            ith,
            nth,
        );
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
        let input_sums: Vec<f32> = input_f32[..n_in]
            .chunks_exact(32)
            .zip(input_q8[..n_in].chunks_exact(32))
            .map(|(values, quantized)| {
                let amax = values
                    .iter()
                    .fold(0.0f32, |current, value| current.max(value.abs()));
                let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
                let sum = quantized
                    .iter()
                    .map(|&value| i32::from(value as i8))
                    .sum::<i32>();
                crate::ops::f16_to_f32(crate::ops::f32_to_f16(sum as f32 * scale))
            })
            .collect();

        #[cfg(target_arch = "x86_64")]
        {
            if crate::ops::has_avx2_fma() {
                let per_thread = (n_out + nth - 1) / nth;
                let my_start = ith * per_thread;
                let my_end = (my_start + per_thread).min(n_out);
                if my_start >= my_end {
                    return;
                }
                let my_out = &mut output[my_start..my_end];
                unsafe {
                    avx2::matmul_q4_1_vs_q8_0_avx2(
                        self.weight,
                        input_q8,
                        input_scales,
                        Some(&input_sums),
                        my_out,
                        n_in,
                        my_start,
                        my_end,
                    );
                    return;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let per_thread = (n_out + nth - 1) / nth;
            let my_start = ith * per_thread;
            let my_end = (my_start + per_thread).min(n_out);
            if my_start < my_end {
                unsafe {
                    neon::matmul_q4_1_vs_q8_0_neon(
                        self.weight,
                        input_q8,
                        input_scales,
                        Some(&input_sums),
                        &mut output[my_start..my_end],
                        n_in,
                        my_start,
                        my_end,
                    );
                }
                return;
            }
        }
        matmul_q4_1_scalar_range(
            self.weight,
            input_q8,
            input_scales,
            Some(&input_sums),
            output,
            n_in,
            n_out,
            ith,
            nth,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[path = "tests_neon.rs"]
mod tests_neon;

#[cfg(test)]
mod tests {
    use super::*;

    fn q4_1_uniform_block(scale: f32, min: f32, nibble: u8) -> Vec<u8> {
        assert!(nibble < 16);
        let mut block = Vec::with_capacity(20);
        block.extend_from_slice(&crate::ops::f32_to_f16(scale).to_le_bytes());
        block.extend_from_slice(&crate::ops::f32_to_f16(min).to_le_bytes());
        let packed = nibble | (nibble << 4);
        for _ in 0..16 {
            block.push(packed);
        }
        block
    }

    #[test]
    fn q4_1_kernel_min_contribution_only() {
        let weight = q4_1_uniform_block(0.0, 1.0, 0);
        let input_q8 = vec![1i8 as u8; 32];
        let input_scales = vec![1.0f32];

        let mut output = [0.0f32; 1];
        let kernel = Q4_1Kernel::new(&weight, 32, 1);
        kernel.forward_prequantized(&input_q8, &input_scales, &mut output, 32, 1, 0, 1);

        assert_eq!(output, [32.0]);
    }

    #[test]
    fn q4_1_float_entry_points_use_the_q8_1_offset_sum() {
        let weight = q4_1_uniform_block(0.0, 1.0, 0);
        let kernel = Q4_1Kernel::new(&weight, 32, 1);
        let input = [1.0; 32];
        let mut levels = [0; 32];
        let mut scales = [0.0; 1];
        crate::ops::quant::q8_0::quantize_q8_0_into(&input, 32, &mut levels, &mut scales);
        let mut direct = [0.0];
        kernel.forward(&input, &mut direct, 32, 1);
        let mut prepared = [0.0];
        kernel.forward_prepared(&input, &levels, &scales, None, &mut prepared, 32, 1, 0, 1);
        let mut raw_q8 = [0.0];
        kernel.forward_prequantized(&levels, &scales, &mut raw_q8, 32, 1, 0, 1);
        // Q8_1 stores F16(unrounded_scale * sum(levels)), not
        // F16(scale) * sum(levels) as in the raw Q8_0 API.
        assert!((direct[0] - 32.0).abs() < 1e-6);
        assert!((prepared[0] - 32.0).abs() < 1e-6);
        assert!((raw_q8[0] - 31.998_047).abs() < 1e-6);
    }

    #[test]
    fn q4_1_embedding_row_reads_the_scale_and_the_minimum() {
        // Two blocks: the first carries a nibble pattern, the second a
        // constant one. The lookup dequantizes as `d * q + m`.
        let mut weight = Vec::new();
        weight.extend_from_slice(&crate::ops::f32_to_f16(0.5).to_le_bytes());
        weight.extend_from_slice(&crate::ops::f32_to_f16(-1.0).to_le_bytes());
        for index in 0..16u8 {
            weight.push(index | ((15 - index) << 4));
        }
        weight.extend_from_slice(&crate::ops::f32_to_f16(0.0).to_le_bytes());
        weight.extend_from_slice(&crate::ops::f32_to_f16(2.0).to_le_bytes());
        for _ in 0..16 {
            weight.push(0x33);
        }

        let mut out = vec![0.0f32; 64];
        crate::ops::embedding::embedding_lookup_q4_1(&weight, 0, 64, &mut out);
        for index in 0..16usize {
            assert_eq!(out[index], index as f32 * 0.5 - 1.0);
            assert_eq!(out[index + 16], (15 - index) as f32 * 0.5 - 1.0);
        }
        for index in 32..64 {
            assert_eq!(out[index], 2.0);
        }
    }

    #[test]
    fn q4_1_kernel_dot_product_only() {
        let weight = q4_1_uniform_block(1.0, 0.0, 1);
        let input_q8 = vec![1i8 as u8; 32];
        let input_scales = vec![1.0f32];

        let mut output = [0.0f32; 1];
        let kernel = Q4_1Kernel::new(&weight, 32, 1);
        kernel.forward_prequantized(&input_q8, &input_scales, &mut output, 32, 1, 0, 1);

        assert_eq!(output, [32.0]);
    }
}
