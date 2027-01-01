//! Q4_K super-block matmul kernel implementation.
//!
//! Q4_K uses 256-element super-blocks (144 bytes).

use super::Kernel;

pub struct Q4_KKernel<'a> {
    pub weight: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
}

impl<'a> Q4_KKernel<'a> {
    pub fn new(data: &'a [u8], n_in: usize, n_out: usize) -> Self {
        Self {
            weight: data,
            n_in,
            n_out,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_embedding_lookup_dequantizes_a_row() {
        let mut weight = vec![0u8; crate::ops::quant::BLOCK_Q4K_SIZE];
        weight[..2].copy_from_slice(&crate::ops::f32_to_f16(1.0).to_le_bytes());
        for scale in &mut weight[4..16] {
            *scale = 1;
        }
        weight[16..].fill(0x11);

        let kernel = Q4_KKernel::new(&weight, crate::ops::quant::QK_K, 1);
        let mut output = vec![0.0f32; crate::ops::quant::QK_K];
        kernel.embedding_lookup(0, crate::ops::quant::QK_K, &mut output);

        assert!(output.iter().all(|value| *value == 1.0));
    }

    #[test]
    fn batched_matches_per_token_dot() {
        use crate::ops::quant::{
            quantize_row_q8_k_into, vec_dot_q4k_q8k, BlockQ8K, BLOCK_Q4K_SIZE, QK_K,
        };

        let n_in = QK_K;
        let n_out = 2;
        let n_tokens = 3;
        let row_bytes = BLOCK_Q4K_SIZE;
        let mut weight = vec![0u8; n_out * row_bytes];
        for (index, value) in weight.iter_mut().enumerate() {
            *value = (index * 37 + 11) as u8;
        }
        for out in 0..n_out {
            let row = out * row_bytes;
            weight[row..row + 2]
                .copy_from_slice(&crate::ops::f32_to_f16(0.5 + out as f32 * 0.25).to_le_bytes());
            weight[row + 2..row + 4].copy_from_slice(&crate::ops::f32_to_f16(0.125).to_le_bytes());
        }
        let input: Vec<f32> = (0..n_tokens * n_in)
            .map(|index| (index as f32 * 0.013).sin())
            .collect();
        let mut expected = vec![0.0f32; n_tokens * n_out];
        let mut q8k = [BlockQ8K {
            d: 0.0,
            qs: [0; 256],
            bsums: [0; 16],
        }];
        for token in 0..n_tokens {
            quantize_row_q8_k_into(&input[token * n_in..(token + 1) * n_in], &mut q8k);
            for out in 0..n_out {
                expected[token * n_out + out] =
                    vec_dot_q4k_q8k(&weight[out * row_bytes..(out + 1) * row_bytes], &q8k);
            }
        }
        let kernel = Q4_KKernel::new(&weight, n_in, n_out);
        let mut actual = vec![0.0f32; n_tokens * n_out];
        kernel.forward_batched(&input, &mut actual, n_in, n_out);
        assert_eq!(actual, expected);
    }
}

impl<'a> Kernel for Q4_KKernel<'a> {
    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        crate::ops::embedding::embedding_lookup_q4_k(self.weight, token_id, n_embd, out);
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
        let per_thread = n_out.div_ceil(nth);
        let start = ith * per_thread;
        let end = (start + per_thread).min(n_out);
        if start >= end {
            return;
        }

        // ponytail: scalar row dequantization; add a Q4_K × Q8_K SIMD kernel if profiling needs it.
        let input: Vec<f32> = input_q8
            .iter()
            .take(n_in)
            .enumerate()
            .map(|(i, &q)| q as i8 as f32 * input_scales[i / 32])
            .collect();
        debug_assert_eq!(n_in % crate::ops::quant::QK_K, 0);
        let blocks = n_in / crate::ops::quant::QK_K;
        let row_bytes = blocks * crate::ops::quant::BLOCK_Q4K_SIZE;
        let mut row = vec![0.0; n_in];
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            crate::ops::quant::dequantize_row_q4_k(
                &self.weight[offset..offset + row_bytes],
                &mut row,
            );
            output[out_idx] = row.iter().zip(&input).map(|(x, y)| x * y).sum();
        }
    }

    fn forward_prepared(
        &self,
        input_f32: &[f32],
        _input_q8: &[u8],
        _input_scales: &[f32],
        q8_k: Option<&[crate::ops::quant::BlockQ8K]>,
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        // GPU path: thread 0 submits one fenced dispatch that covers all
        // rows; the rest of the pool returns. Mirrors the Q8_0 path in
        // `ops::kernel::q8_0::parallel::matmul_q8_0_quantized_parallel_rows`.
        #[cfg(feature = "vulkan")]
        {
            use std::sync::atomic::Ordering;
            static Q4K_GPU_DISABLED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !Q4K_GPU_DISABLED.load(Ordering::Relaxed) && crate::ops::gpu_matmul_active() {
                if let Some(ctx) = crate::ops::get_vulkan_context() {
                    if ith == 0 {
                        match crate::vulkan::matmul_q4k::matmul_q4_k(
                            ctx,
                            self.weight,
                            &input_f32[..n_in],
                            1,
                            n_in,
                            n_out,
                            output,
                        ) {
                            Ok(()) => return,
                            Err(crate::vulkan::VulkanError::UnsupportedShape(_)) => {
                                // Shape doesn't fit the cached runtime — fall
                                // back to CPU for this matmul and every
                                // subsequent one (the runtime is shared
                                // process-wide).
                                Q4K_GPU_DISABLED.store(true, Ordering::Relaxed);
                            }
                            Err(_) => {
                                // mark_gpu_broken already happened inside
                                // matmul_q4_k; the GPU path is gone.
                                return;
                            }
                        }
                    } else {
                        // GPU covers all rows; this thread has nothing to do.
                        return;
                    }
                }
            }
        }

        let per_thread = n_out.div_ceil(nth);
        let start = ith * per_thread;
        let end = (start + per_thread).min(n_out);
        if start >= end {
            return;
        }

        // Use caller-prepared Q8_K if provided (shared across threads);
        // otherwise each thread re-quantizes the same input (legacy path).
        let owned_q8k;
        let input_q8_k: &[crate::ops::quant::BlockQ8K] = match q8_k {
            Some(buf) => buf,
            None => {
                owned_q8k = crate::ops::quant::quantize_row_q8_k(&input_f32[..n_in]);
                &owned_q8k
            }
        };
        debug_assert_eq!(n_in % crate::ops::quant::QK_K, 0);
        let blocks = n_in / crate::ops::quant::QK_K;
        let row_bytes = blocks * crate::ops::quant::BLOCK_Q4K_SIZE;
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            output[out_idx] = crate::ops::quant::vec_dot_q4k_q8k(
                &self.weight[offset..offset + row_bytes],
                input_q8_k,
            );
        }
    }

    /// Batched matmul over f32 activations: quantize each token to Q8_K once
    /// and keep each output weight row resident while walking the token
    /// batch. The trait default would quantize the token to Q8_0 (unused by
    /// Q4_K), re-quantize it to Q8_K, and re-read every weight row per token.
    fn forward_batched(&self, input: &[f32], output: &mut [f32], n_in: usize, n_out: usize) {
        if input.is_empty() || n_out == 0 {
            return;
        }
        debug_assert!(n_in > 0);
        let n_tokens = input.len() / n_in;
        debug_assert_eq!(input.len(), n_tokens * n_in);
        debug_assert_eq!(output.len(), n_tokens * n_out);
        #[cfg(feature = "vulkan")]
        if crate::ops::gpu_matmul_active() {
            // This path stays per-token: `forward_prepared` submits one device
            // matmul per token, so the 64x64 cache tiling in `dot_batched_rows`
            // below applies only to the host path.
            for token in 0..n_tokens {
                self.forward_prepared(
                    &input[token * n_in..(token + 1) * n_in],
                    &[],
                    &[],
                    None,
                    &mut output[token * n_out..(token + 1) * n_out],
                    n_in,
                    n_out,
                    0,
                    1,
                );
            }
            return;
        }
        debug_assert_eq!(n_in % crate::ops::quant::QK_K, 0);
        let blocks = n_in / crate::ops::quant::QK_K;
        let mut q8k = vec![
            crate::ops::quant::BlockQ8K {
                d: 0.0,
                qs: [0; 256],
                bsums: [0; 16],
            };
            n_tokens * blocks
        ];
        for token in 0..n_tokens {
            let input_row = &input[token * n_in..(token + 1) * n_in];
            crate::ops::quant::quantize_row_q8_k_into(
                input_row,
                &mut q8k[token * blocks..(token + 1) * blocks],
            );
        }
        let row_bytes = blocks * crate::ops::quant::BLOCK_Q4K_SIZE;
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            super::dot_batched_rows(
                self.weight,
                &q8k,
                output,
                n_tokens,
                blocks,
                n_out,
                row_bytes,
                |row, q8| unsafe { crate::ops::quant::vec_dot_q4k_q8k_avx2_direct(row, q8) },
            );
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
            super::dot_batched_rows(
                self.weight,
                &q8k,
                output,
                n_tokens,
                blocks,
                n_out,
                row_bytes,
                |row, q8| unsafe { crate::ops::quant::neon_k::vec_dot_q4k_q8k_neon(row, q8) },
            );
            return;
        }
        super::dot_batched_rows(
            self.weight,
            &q8k,
            output,
            n_tokens,
            blocks,
            n_out,
            row_bytes,
            crate::ops::quant::vec_dot_q4k_q8k,
        );
    }
}
