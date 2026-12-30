//! Strided weighted value reduction for attention output computation.
//!
//! Given attention weights (`scores`) and a strided value matrix, computes:
//!   `output[dim] = sum_{token} scores[token] * values[token][dim]`
//!
//! The value matrix is laid out as `[n_tokens][row_stride]` where each
//! token's value vector starts at `base + token * row_stride + head_offset`
//! and has `head_width` contiguous elements.
//!
//! Internally dispatches to NEON (aarch64) or AVX2 (x86_64) with a scalar
//! fallback. Callers never see `target_arch` or SIMD types.

use super::super::has_avx2_fma;
use super::super::has_neon;

/// Compute `output[dim] = sum_{token} scores[token] * values[token][dim]`
/// for `dim` in `0..head_width`.
///
/// - `values`: flat slice containing the value matrix
/// - `scores`: attention weights, length `n_tokens`
/// - `output`: output buffer, length `head_width` (will be zero-filled)
/// - `base`: byte offset (in elements) to the first token's value vector
/// - `row_stride`: element stride between consecutive tokens
/// - `head_offset`: element offset within each row to the head's value
/// - `n_tokens`: number of tokens (rows) to reduce
/// - `head_width`: number of contiguous value elements per token
#[inline]
pub fn attention_value_reduce(
    values: &[f32],
    scores: &[f32],
    output: &mut [f32],
    base: usize,
    row_stride: usize,
    head_offset: usize,
    n_tokens: usize,
    head_width: usize,
) {
    debug_assert!(output.len() >= head_width);
    debug_assert!(scores.len() >= n_tokens);
    output[..head_width].fill(0.0);

    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                attention_value_reduce_neon(
                    values,
                    scores,
                    output,
                    base,
                    row_stride,
                    head_offset,
                    n_tokens,
                    head_width,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                attention_value_reduce_avx2(
                    values,
                    scores,
                    output,
                    base,
                    row_stride,
                    head_offset,
                    n_tokens,
                    head_width,
                );
            }
            return;
        }
    }
    attention_value_reduce_scalar(
        values,
        scores,
        output,
        base,
        row_stride,
        head_offset,
        n_tokens,
        head_width,
    );
}

#[inline(always)]
fn attention_value_reduce_scalar(
    values: &[f32],
    scores: &[f32],
    output: &mut [f32],
    base: usize,
    row_stride: usize,
    head_offset: usize,
    n_tokens: usize,
    head_width: usize,
) {
    for token in 0..n_tokens {
        let weight = scores[token];
        let start = base + token * row_stride + head_offset;
        for (out, &v) in output[..head_width]
            .iter_mut()
            .zip(&values[start..start + head_width])
        {
            *out += weight * v;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn attention_value_reduce_neon(
    values: &[f32],
    scores: &[f32],
    output: &mut [f32],
    base: usize,
    row_stride: usize,
    head_offset: usize,
    n_tokens: usize,
    head_width: usize,
) {
    use std::arch::aarch64::*;
    // The token loop is outermost so each token's value vector is read once,
    // contiguously, and the score is broadcast once for the whole width
    // instead of once per dimension block.
    //
    // The accumulation order per element is unchanged: for a fixed dimension
    // the terms still arrive in token order, so the result is the one the
    // dimension-outer form produced.
    let zero = vdupq_n_f32(0.0);
    let mut dim = 0;
    while dim + 64 <= head_width {
        let mut a0 = zero;
        let mut a1 = zero;
        let mut a2 = zero;
        let mut a3 = zero;
        let mut a4 = zero;
        let mut a5 = zero;
        let mut a6 = zero;
        let mut a7 = zero;
        let mut a8 = zero;
        let mut a9 = zero;
        let mut a10 = zero;
        let mut a11 = zero;
        let mut a12 = zero;
        let mut a13 = zero;
        let mut a14 = zero;
        let mut a15 = zero;
        for token in 0..n_tokens {
            let start = base + token * row_stride + head_offset + dim;
            let weight = vdupq_n_f32(scores[token]);
            let values = values.as_ptr().add(start);
            a0 = vfmaq_f32(a0, weight, vld1q_f32(values));
            a1 = vfmaq_f32(a1, weight, vld1q_f32(values.add(4)));
            a2 = vfmaq_f32(a2, weight, vld1q_f32(values.add(8)));
            a3 = vfmaq_f32(a3, weight, vld1q_f32(values.add(12)));
            a4 = vfmaq_f32(a4, weight, vld1q_f32(values.add(16)));
            a5 = vfmaq_f32(a5, weight, vld1q_f32(values.add(20)));
            a6 = vfmaq_f32(a6, weight, vld1q_f32(values.add(24)));
            a7 = vfmaq_f32(a7, weight, vld1q_f32(values.add(28)));
            a8 = vfmaq_f32(a8, weight, vld1q_f32(values.add(32)));
            a9 = vfmaq_f32(a9, weight, vld1q_f32(values.add(36)));
            a10 = vfmaq_f32(a10, weight, vld1q_f32(values.add(40)));
            a11 = vfmaq_f32(a11, weight, vld1q_f32(values.add(44)));
            a12 = vfmaq_f32(a12, weight, vld1q_f32(values.add(48)));
            a13 = vfmaq_f32(a13, weight, vld1q_f32(values.add(52)));
            a14 = vfmaq_f32(a14, weight, vld1q_f32(values.add(56)));
            a15 = vfmaq_f32(a15, weight, vld1q_f32(values.add(60)));
        }
        let output = output.as_mut_ptr().add(dim);
        vst1q_f32(output, a0);
        vst1q_f32(output.add(4), a1);
        vst1q_f32(output.add(8), a2);
        vst1q_f32(output.add(12), a3);
        vst1q_f32(output.add(16), a4);
        vst1q_f32(output.add(20), a5);
        vst1q_f32(output.add(24), a6);
        vst1q_f32(output.add(28), a7);
        vst1q_f32(output.add(32), a8);
        vst1q_f32(output.add(36), a9);
        vst1q_f32(output.add(40), a10);
        vst1q_f32(output.add(44), a11);
        vst1q_f32(output.add(48), a12);
        vst1q_f32(output.add(52), a13);
        vst1q_f32(output.add(56), a14);
        vst1q_f32(output.add(60), a15);
        dim += 64;
    }
    while dim + 8 <= head_width {
        let mut acc0 = zero;
        let mut acc1 = zero;
        for token in 0..n_tokens {
            let start = base + token * row_stride + head_offset + dim;
            let weight = vdupq_n_f32(scores[token]);
            let values = values.as_ptr().add(start);
            acc0 = vfmaq_f32(acc0, weight, vld1q_f32(values));
            acc1 = vfmaq_f32(acc1, weight, vld1q_f32(values.add(4)));
        }
        vst1q_f32(output.as_mut_ptr().add(dim), acc0);
        vst1q_f32(output.as_mut_ptr().add(dim + 4), acc1);
        dim += 8;
    }
    while dim < head_width {
        let mut sum = 0.0f32;
        for token in 0..n_tokens {
            let start = base + token * row_stride + head_offset + dim;
            sum += scores[token] * *values.get_unchecked(start);
        }
        *output.get_unchecked_mut(dim) = sum;
        dim += 1;
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn attention_value_reduce_avx2(
    values: &[f32],
    scores: &[f32],
    output: &mut [f32],
    base: usize,
    row_stride: usize,
    head_offset: usize,
    n_tokens: usize,
    head_width: usize,
) {
    use std::arch::x86_64::*;
    // The token loop is outermost so each token's value vector is read once,
    // contiguously, and the score is broadcast once for the whole width
    // instead of once per dimension block.
    //
    // The dimension-outer form this replaces read 32 of every 64-byte line
    // and streamed the whole value matrix once per dimension block, so a
    // 64-wide head was walked eight times. The accumulation order per element
    // is unchanged: for a fixed dimension the terms still arrive in token
    // order, so the result is bit-for-bit the one the dimension-outer form
    // produced.
    let mut dim = 0;
    while dim + 8 <= head_width {
        // Up to eight 8-wide accumulators (64 dimensions) are held at once.
        let blocks = (head_width - dim).min(64) / 8;
        let mut acc = [_mm256_setzero_ps(); 8];
        for token in 0..n_tokens {
            let start = base + token * row_stride + head_offset + dim;
            let weight = _mm256_set1_ps(scores[token]);
            for block in 0..blocks {
                let v = _mm256_loadu_ps(values.as_ptr().add(start + block * 8));
                acc[block] = _mm256_fmadd_ps(weight, v, acc[block]);
            }
        }
        for block in 0..blocks {
            _mm256_storeu_ps(output.as_mut_ptr().add(dim + block * 8), acc[block]);
        }
        dim += blocks * 8;
    }
    while dim < head_width {
        let mut sum = 0.0f32;
        for token in 0..n_tokens {
            let start = base + token * row_stride + head_offset + dim;
            sum += scores[token] * *values.get_unchecked(start);
        }
        *output.get_unchecked_mut(dim) = sum;
        dim += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dimension-outer form the token-outer one replaced: for each
    /// dimension block, walk every token. It reads 32 of every 64-byte line
    /// and streams the whole value matrix once per block, but it is the
    /// reference the current form has to agree with bit for bit.
    fn reference_dimension_outer(
        values: &[f32],
        scores: &[f32],
        output: &mut [f32],
        base: usize,
        row_stride: usize,
        head_offset: usize,
        n_tokens: usize,
        head_width: usize,
    ) {
        output[..head_width].fill(0.0);
        let mut dim = 0;
        while dim + 8 <= head_width {
            // One accumulator per lane, each taking the terms in token
            // order -- the same sequence the vector form used.
            let mut acc = [0.0f32; 8];
            for token in 0..n_tokens {
                let start = base + token * row_stride + head_offset + dim;
                let weight = scores[token];
                for lane in 0..8 {
                    acc[lane] = weight.mul_add(values[start + lane], acc[lane]);
                }
            }
            for lane in 0..8 {
                output[dim + lane] = acc[lane];
            }
            dim += 8;
        }
        while dim < head_width {
            let mut sum = 0.0f32;
            for token in 0..n_tokens {
                let start = base + token * row_stride + head_offset + dim;
                sum += scores[token] * values[start];
            }
            output[dim] = sum;
            dim += 1;
        }
    }

    /// The token-outer form must agree with the dimension-outer one bit for
    /// bit: for a fixed dimension the terms still arrive in token order.
    #[test]
    fn the_token_outer_form_matches_the_dimension_outer_one_bitwise() {
        for (n_tokens, head_width, row_stride, head_offset) in [
            (1usize, 8usize, 8usize, 0usize),
            (7, 64, 96, 16),
            (33, 64, 64, 0),
            (16, 24, 40, 8),
            (5, 12, 16, 4),
            (64, 128, 192, 64),
            (8, 72, 80, 0),
            (3, 130, 136, 0),
            (9, 96, 128, 32),
            (11, 40, 48, 8),
        ] {
            let values: Vec<f32> = (0..n_tokens * row_stride)
                .map(|i| ((i as f32) * 0.37).sin() * 3.0)
                .collect();
            let scores: Vec<f32> = (0..n_tokens).map(|i| (i as f32 * 0.11).cos()).collect();
            let mut actual = vec![0.0f32; head_width];
            let mut expected = vec![0.0f32; head_width];
            attention_value_reduce(
                &values,
                &scores,
                &mut actual,
                0,
                row_stride,
                head_offset,
                n_tokens,
                head_width,
            );
            reference_dimension_outer(
                &values,
                &scores,
                &mut expected,
                0,
                row_stride,
                head_offset,
                n_tokens,
                head_width,
            );
            for (index, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "tokens={n_tokens} width={head_width} stride={row_stride} \
                     offset={head_offset}: element {index} moved"
                );
            }
        }
    }

    #[test]
    fn scalar_and_simd_match_single_token() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let scores = [1.0];
        let mut out = vec![0.0f32; 4];
        attention_value_reduce(&values, &scores, &mut out, 0, 4, 0, 1, 4);
        assert_eq!(&out[..4], &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn scalar_and_simd_match_multi_token() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let scores = [0.25, 0.75];
        let mut out = vec![0.0f32; 4];
        attention_value_reduce(&values, &scores, &mut out, 0, 4, 0, 2, 4);
        let expected = [
            0.25 * 1.0 + 0.75 * 5.0,
            0.25 * 2.0 + 0.75 * 6.0,
            0.25 * 3.0 + 0.75 * 7.0,
            0.25 * 4.0 + 0.75 * 8.0,
        ];
        for (a, &b) in out[..4].iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn handles_head_offset_and_stride() {
        let values = [0.0, 0.0, 10.0, 20.0, 0.0, 0.0, 30.0, 40.0];
        let scores = [0.5, 0.5];
        let mut out = vec![0.0f32; 2];
        attention_value_reduce(&values, &scores, &mut out, 0, 4, 2, 2, 2);
        assert!((out[0] - 20.0).abs() < 1e-5);
        assert!((out[1] - 30.0).abs() < 1e-5);
    }

    #[test]
    fn handles_non_power_of_2_width() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let scores = [0.5, 0.5];
        let mut out = vec![0.0f32; 3];
        attention_value_reduce(&values, &scores, &mut out, 0, 3, 0, 2, 3);
        assert!((out[0] - 2.5).abs() < 1e-5);
        assert!((out[1] - 3.5).abs() < 1e-5);
        assert!((out[2] - 4.5).abs() < 1e-5);
    }
}
