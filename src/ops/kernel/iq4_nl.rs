//! IQ4_NL block matmul kernel implementation.
//!
//! IQ4_NL uses 32-element blocks (18 bytes), same layout as Q4_0 but with
//! a non-linear 16-entry lookup table instead of linear `(nibble - 8) * d`.
//! The hot path uses the scalar IQ4_NL × Q8_K kernel
//! (`vec_dot_iq4_nl_q8k_scalar`); an AVX2 SIMD variant can be added later.

use super::Kernel;

pub struct IQ4NLKernel<'a> {
    pub weight: &'a [u8],
    pub n_in: usize,
    pub n_out: usize,
}

impl<'a> IQ4NLKernel<'a> {
    pub const BLOCK_ELEMENTS: usize = 32;
    pub const BLOCK_BYTES: usize = 18;

    pub fn new(data: &'a [u8], n_in: usize, n_out: usize) -> Self {
        Self {
            weight: data,
            n_in,
            n_out,
        }
    }
}

impl<'a> Kernel for IQ4NLKernel<'a> {
    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.weight)
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        crate::ops::embedding::embedding_lookup_iq4_nl(self.weight, token_id, n_embd, out);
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

        let input: Vec<f32> = input_q8
            .iter()
            .take(n_in)
            .enumerate()
            .map(|(i, &q)| q as i8 as f32 * input_scales[i / 32])
            .collect();
        let row_bytes = n_in / Self::BLOCK_ELEMENTS * Self::BLOCK_BYTES;
        let mut row = vec![0.0f32; n_in];
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            crate::ops::quant::dequantize_row_iq4_nl(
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
        let per_thread = n_out.div_ceil(nth);
        let start = ith * per_thread;
        let end = (start + per_thread).min(n_out);
        if start >= end {
            return;
        }

        let row_bytes = n_in / Self::BLOCK_ELEMENTS * Self::BLOCK_BYTES;
        for out_idx in start..end {
            let offset = out_idx * row_bytes;
            if let Some(q8k_buf) = q8_k {
                output[out_idx] = crate::ops::quant::vec_dot_iq4_nl_q8k(
                    &self.weight[offset..offset + row_bytes],
                    q8k_buf,
                );
            } else {
                let owned_q8k = crate::ops::quant::quantize_row_q8_k(&input_f32[..n_in]);
                output[out_idx] = crate::ops::quant::vec_dot_iq4_nl_q8k(
                    &self.weight[offset..offset + row_bytes],
                    &owned_q8k,
                );
            }
        }
    }
}

/// Inkling 2 expert widths need the GGUF IQ4_NL × Q8_0 dot contract.
pub(crate) fn matmul_q8_0(
    weight: &super::Weight<'_>,
    input: &[f32],
    q8: &mut [u8],
    scales: &mut [f32],
    output: &mut [f32],
    pool: &crate::core::thread_pool::ComputePool,
) {
    let data = weight.kernel.weight_bytes().expect("IQ4_NL storage");
    let row_bytes = input.len() / 32 * 18;
    let q8 = &mut q8[..input.len()];
    let scales = &mut scales[..input.len() / 32];
    crate::ops::quantize_q8_0_into(input, input.len(), q8, scales);
    let count = output.len();
    let ptr = output.as_mut_ptr();
    pool.compute(|ith, nth| {
        let start = (ith * count.div_ceil(nth)).min(count);
        let end = (start + count.div_ceil(nth)).min(count);
        // Each worker exclusively owns this range until compute joins.
        let out = unsafe { std::slice::from_raw_parts_mut(ptr.add(start), end - start) };
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            for (dst, row) in out.iter_mut().zip(data.chunks_exact(row_bytes).skip(start)) {
                *dst = unsafe { dot_q8_0_avx2(row, q8, scales) };
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
            for (dst, row) in out.iter_mut().zip(data.chunks_exact(row_bytes).skip(start)) {
                *dst = unsafe { dot_q8_0_neon(row, q8, scales) };
            }
            return;
        }
        for (dst, row) in out.iter_mut().zip(data.chunks_exact(row_bytes).skip(start)) {
            *dst = dot_q8_0_scalar(row, q8, scales);
        }
    });
}

fn dot_q8_0_scalar(weight: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    use crate::ops::quant::iq_tables::KVALUES_IQ4NL;
    weight
        .chunks_exact(18)
        .zip(q8.chunks_exact(32))
        .zip(scales)
        .map(|((block, q), &scale)| {
            let mut dot = 0;
            for (i, &packed) in block[2..].iter().enumerate() {
                dot += KVALUES_IQ4NL[(packed & 15) as usize] as i32 * q[i] as i8 as i32;
                dot += KVALUES_IQ4NL[(packed >> 4) as usize] as i32 * q[16 + i] as i8 as i32;
            }
            let d = crate::ops::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            d * scale * dot as f32
        })
        .sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q8_0_avx2(weight: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let lut = _mm_loadu_si128(crate::ops::quant::iq_tables::KVALUES_IQ4NL.as_ptr().cast());
    let mask = _mm_set1_epi8(15);
    let mut out = 0.0;
    for ((block, q), &scale) in weight.chunks_exact(18).zip(q8.chunks_exact(32)).zip(scales) {
        let nibbles = _mm_loadu_si128(block.as_ptr().add(2).cast());
        let lo = _mm_shuffle_epi8(lut, _mm_and_si128(nibbles, mask));
        let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(nibbles, 4), mask));
        let lo_q = _mm_loadu_si128(q.as_ptr().cast());
        let hi_q = _mm_loadu_si128(q.as_ptr().add(16).cast());
        let lo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(lo), _mm256_cvtepi8_epi16(lo_q));
        let hi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(hi), _mm256_cvtepi8_epi16(hi_q));
        let sum = _mm256_add_epi32(lo, hi);
        let sum = _mm_add_epi32(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256(sum, 1),
        );
        let sum = _mm_hadd_epi32(sum, sum);
        let dot = _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        out += d * scale * dot as f32;
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_neon(weight: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let lut = vld1q_s8(crate::ops::quant::iq_tables::KVALUES_IQ4NL.as_ptr());
    let mask = vdupq_n_u8(15);
    let mut out = 0.0;
    let mut terms = weight
        .chunks_exact(18)
        .zip(q8.chunks_exact(32))
        .zip(scales)
        .map(|((block, q), &scale)| {
            let nibbles = vld1q_u8(block.as_ptr().add(2));
            let lo = vqtbl1q_s8(lut, vandq_u8(nibbles, mask));
            let hi = vqtbl1q_s8(lut, vshrq_n_u8::<4>(nibbles));
            let lo_q = vld1q_s8(q.as_ptr().cast());
            let hi_q = vld1q_s8(q.as_ptr().add(16).cast());
            let sum = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, lo_q), hi, hi_q);
            let d = crate::ops::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            (d * scale, vaddvq_s32(sum) as f32)
        });
    while let Some((scale, dot)) = terms.next() {
        if let Some((next_scale, next_dot)) = terms.next() {
            out += scale.mul_add(dot, next_scale * next_dot);
        } else {
            out = scale.mul_add(dot, out);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4_q8_0_includes_all_36_blocks_of_an_expert_row() {
        let mut row = vec![0u8; 36 * 18];
        row[35 * 18..35 * 18 + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        row[35 * 18 + 2..].fill(0xf0);
        let q8 = vec![1; 1152];
        let scales = vec![0.5; 36];
        let expected = -112.0;
        assert_eq!(dot_q8_0_scalar(&row, &q8, &scales), expected);
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            assert_eq!(unsafe { dot_q8_0_avx2(&row, &q8, &scales) }, expected);
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
            assert_eq!(unsafe { dot_q8_0_neon(&row, &q8, &scales) }, expected);
        }
    }
}
