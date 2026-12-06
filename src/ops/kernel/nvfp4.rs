//! GGUF NVFP4 uses four UE4M3 scales and four E2M1 sub-blocks per 64 weights.
use super::Kernel;

pub(crate) struct Nvfp4<'a>(pub(crate) &'a [u8]);

const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

const SCALES: [f32; 256] = {
    let mut values = [0.0; 256];
    let mut i = 1;
    while i < values.len() {
        if i != 127 {
            let exponent = (i >> 3) & 15;
            let mantissa = i & 7;
            values[i] = if exponent == 0 {
                mantissa as f32 / 1024.0
            } else {
                ((8 + mantissa) << exponent) as f32 / 2048.0
            };
        }
        i += 1;
    }
    values
};

impl Kernel for Nvfp4<'_> {
    fn weight_bytes(&self) -> Option<&[u8]> {
        Some(self.0)
    }

    fn supports_embedding_lookup(&self) -> bool {
        true
    }

    fn embedding_lookup(&self, token_id: u32, n_embd: usize, out: &mut [f32]) {
        let bytes = n_embd / 64 * 36;
        let row = &self.0[token_id as usize * bytes..][..bytes];
        for (block, values) in row.chunks_exact(36).zip(out.chunks_exact_mut(64)) {
            for group in 0..4 {
                let scale = SCALES[block[group] as usize];
                for j in 0..8 {
                    let q = block[4 + group * 8 + j];
                    values[group * 16 + j] = scale * E2M1_DOUBLED[(q & 15) as usize] as f32;
                    values[group * 16 + 8 + j] = scale * E2M1_DOUBLED[(q >> 4) as usize] as f32;
                }
            }
        }
    }

    fn forward_prequantized(
        &self,
        q8: &[u8],
        scales: &[f32],
        output: &mut [f32],
        n_in: usize,
        n_out: usize,
        ith: usize,
        nth: usize,
    ) {
        let row_bytes = n_in / 64 * 36;
        let rows = n_out.div_ceil(nth);
        let start = (ith * rows).min(n_out);
        let end = (start + rows).min(n_out);
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            for (out, row) in output[start..end]
                .iter_mut()
                .zip(self.0.chunks_exact(row_bytes).skip(start))
            {
                *out = unsafe { dot_avx2(row, q8, scales) };
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
            for (out, row) in output[start..end]
                .iter_mut()
                .zip(self.0.chunks_exact(row_bytes).skip(start))
            {
                *out = unsafe { dot_neon(row, q8, scales) };
            }
            return;
        }
        for (out, row) in output[start..end]
            .iter_mut()
            .zip(self.0.chunks_exact(row_bytes).skip(start))
        {
            *out = dot(row, q8, scales);
        }
    }
}

fn dot(w: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    let mut out = 0.0;
    for (block, (w, q)) in w.chunks_exact(36).zip(q8.chunks_exact(64)).enumerate() {
        for group in 0..4 {
            let mut sum = 0;
            for j in 0..8 {
                let byte = w[4 + group * 8 + j];
                sum += E2M1_DOUBLED[(byte & 15) as usize] as i32 * q[16 * group + j] as i8 as i32;
                sum +=
                    E2M1_DOUBLED[(byte >> 4) as usize] as i32 * q[16 * group + 8 + j] as i8 as i32;
            }
            out += scales[2 * block + group / 2] * SCALES[w[group] as usize] * sum as f32;
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_neon(w: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    use std::arch::aarch64::*;

    let lut = vld1q_s8(E2M1_DOUBLED.as_ptr());
    let mask = vdupq_n_u8(15);
    let mut acc = vdupq_n_f32(0.0);
    for (index, (weights, activations)) in w.chunks_exact(36).zip(q8.chunks_exact(64)).enumerate() {
        let products = |offset: usize| {
            let codes = vld1q_u8(weights.as_ptr().add(4 + offset));
            let low = vqtbl1q_s8(lut, vandq_u8(codes, mask));
            let high = vqtbl1q_s8(lut, vshrq_n_u8::<4>(codes));
            let input = activations.as_ptr().add(offset * 2).cast();
            let first = vld1q_s8(input);
            let second = vld1q_s8(input.add(16));
            let a = vcombine_s8(vget_low_s8(first), vget_low_s8(second));
            let b = vcombine_s8(vget_high_s8(first), vget_high_s8(second));
            vdotq_s32(vdotq_s32(vdupq_n_s32(0), low, a), high, b)
        };
        let sums = vpaddq_s32(products(0), products(16));
        let first = scales[index * 2];
        let second = scales[index * 2 + 1];
        let scaled = [
            SCALES[weights[0] as usize] * first,
            SCALES[weights[1] as usize] * first,
            SCALES[weights[2] as usize] * second,
            SCALES[weights[3] as usize] * second,
        ];
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vld1q_f32(scaled.as_ptr()));
    }
    vaddvq_f32(acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(w: &[u8], q8: &[u8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let lut = _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast());
    let mask = _mm_set1_epi8(15);
    let mut out = 0.0;
    for (block, (w, q)) in w.chunks_exact(36).zip(q8.chunks_exact(64)).enumerate() {
        for group in 0..4 {
            let bytes = _mm_loadl_epi64(w.as_ptr().add(4 + group * 8).cast());
            let lo = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, mask));
            let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
            let expanded = _mm_unpacklo_epi64(lo, hi);
            let activation = _mm_loadu_si128(q.as_ptr().add(group * 16).cast());
            let pairs = _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(expanded),
                _mm256_cvtepi8_epi16(activation),
            );
            let sum = _mm_add_epi32(
                _mm256_castsi256_si128(pairs),
                _mm256_extracti128_si256(pairs, 1),
            );
            let sum = _mm_hadd_epi32(sum, sum);
            let sum = _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
            out += scales[2 * block + group / 2] * SCALES[w[group] as usize] * sum as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_applies_each_subblock_scale_and_q8_scale() {
        let mut block = [0x71; 36];
        block[..4].copy_from_slice(&[0x38, 0x40, 0x48, 0x7f]);
        let mut values = [0.0; 64];
        Nvfp4(&block).embedding_lookup(0, 64, &mut values);
        assert_eq!(
            &[values[0], values[8], values[16], values[32], values[48]],
            &[0.5, 6.0, 1.0, 2.0, 0.0]
        );
        assert_eq!(dot(&block, &[1; 64], &[1.0, 0.5]), 260.0);
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            assert_eq!(unsafe { dot_avx2(&block, &[1; 64], &[1.0, 0.5]) }, 260.0);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn nvfp4_neon_preserves_each_subblock_across_weight_blocks() {
        if !crate::ops::has_neon() || !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut weights: Vec<u8> = (0..108).map(|index| (index * 97 + 37) as u8).collect();
        for (index, block) in weights.chunks_exact_mut(36).enumerate() {
            block[..4].copy_from_slice(&[0x20 + (index * 3) as u8, 0x31, 0x48, 0x7f]);
        }
        let input: Vec<u8> = (0..192).map(|index| (index * 19 + 11) as u8).collect();
        let scales = [0.015, 0.013, 0.03, 0.021, 0.0095, 0.041];
        let expected = dot(&weights, &input, &scales);
        let actual = unsafe { dot_neon(&weights, &input, &scales) };
        assert!(expected.abs() > 1.0);
        assert!((actual - expected).abs() <= 1e-6 * expected.abs());
    }
}
