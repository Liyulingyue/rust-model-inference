//! Q2_K super-block matmul kernel implementation.
//!
//! Q2_K uses 256-element super-blocks (84 bytes). The hot path dispatches to
//! the AVX2 Q2_K × Q8_K kernel in `super::avx2_k` (`vec_dot_q2k_q8k_avx2`);
//! non-x86_64 targets fall back to `vec_dot_q2k_q8k_scalar`.

use super::Kernel;

pub struct Q2_KKernel<'a> {
    pub weight: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
}

impl<'a> Q2_KKernel<'a> {
    pub const BLOCK_ELEMENTS: usize = 256;
    pub const BLOCK_BYTES: usize = 84;

    pub fn new(data: &'a [u8], n_in: usize, n_out: usize) -> Self {
        Self {
            weight: data,
            n_in,
            n_out,
        }
    }
}

impl<'a> Kernel for Q2_KKernel<'a> {
    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        let row_bytes = n_embd / Self::BLOCK_ELEMENTS * Self::BLOCK_BYTES;
        let offset = token_id as usize * row_bytes;
        crate::ops::quant::dequantize_row_q2_k(&self.weight[offset..offset + row_bytes], out);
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

        let owned_input: Vec<f32>;
        let input_f32: &Vec<f32> = if !input_q8.is_empty() && !input_scales.is_empty() {
            owned_input = input_q8
                .iter()
                .take(n_in)
                .enumerate()
                .map(|(i, &q)| q as i8 as f32 * input_scales[i / 32])
                .collect();
            &owned_input
        } else {
            static EMPTY: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
            EMPTY.get_or_init(Vec::new)
        };

        let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q2K_SIZE;
        let mut row = vec![0.0f32; n_in];
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            crate::ops::quant::dequantize_row_q2_k(
                &self.weight[offset..offset + row_bytes],
                &mut row,
            );
            if input_f32.is_empty() {
                output[out_idx] = 0.0;
            } else {
                output[out_idx] = row.iter().zip(input_f32.iter()).map(|(w, x)| w * x).sum();
            }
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
        // rows; the rest of the pool returns. Mirrors the Q4_K kernel's
        // `forward_prepared` GPU hook (`ops::kernel::q4_k.rs`), routed through
        // the shared per-format runtime in `vulkan::matmul_iq`.
        #[cfg(feature = "vulkan")]
        {
            use std::sync::atomic::Ordering;
            static Q2K_GPU_DISABLED: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !Q2K_GPU_DISABLED.load(Ordering::Relaxed) && crate::ops::gpu_matmul_active() {
                if let Some(ctx) = crate::ops::get_vulkan_context() {
                    if ith == 0 {
                        match crate::vulkan::matmul_iq::matmul_iq(
                            ctx,
                            crate::vulkan::ops::GpuWeightFormat::Q2_K,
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
                                Q2K_GPU_DISABLED.store(true, Ordering::Relaxed);
                            }
                            Err(_) => {
                                // mark_gpu_broken already happened inside
                                // matmul_iq; the GPU path is gone.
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

        let row_bytes = n_in / crate::ops::quant::QK_K * crate::ops::quant::BLOCK_Q2K_SIZE;
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            if let Some(q8k_buf) = q8_k {
                output[out_idx] = crate::ops::quant::vec_dot_q2k_q8k(
                    &self.weight[offset..offset + row_bytes],
                    q8k_buf,
                );
            } else {
                let owned_q8k = crate::ops::quant::quantize_row_q8_k(&input_f32[..n_in]);
                output[out_idx] = crate::ops::quant::vec_dot_q2k_q8k(
                    &self.weight[offset..offset + row_bytes],
                    &owned_q8k,
                );
            }
        }
    }
}
