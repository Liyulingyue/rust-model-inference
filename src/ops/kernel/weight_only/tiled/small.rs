//! For a few tokens, decode each Q4_0 block directly in registers and
//! reuse it across those rows. No panel allocation or activation rounding.
use super::{ComputePool, BLOCK};
use crate::ops::kernel::q4_0::Q4_0Kernel;
const BYTES: usize = Q4_0Kernel::BLOCK_BYTES;

/// Caller checked the SIMD features and the row-major input and output shapes.
pub(super) unsafe fn project(
    input: &[f32],
    weights: &[u8],
    output: &mut [f32],
    rows: usize,
    columns: usize,
    pool: &ComputePool,
) -> Result<(), String> {
    let width = input.len() / rows;
    let stride = width / BLOCK * BYTES;
    if stride.checked_mul(columns) != Some(weights.len()) {
        return Err("inconsistent Q4_0 block count".into());
    }
    match rows {
        1 => run::<1>(input, weights, output, columns, pool),
        2 => run::<2>(input, weights, output, columns, pool),
        3 => run::<3>(input, weights, output, columns, pool),
        4 => run::<4>(input, weights, output, columns, pool),
        5 => run::<5>(input, weights, output, columns, pool),
        6 => run::<6>(input, weights, output, columns, pool),
        7 => run::<7>(input, weights, output, columns, pool),
        8 => run::<8>(input, weights, output, columns, pool),
        _ => return Err("small Q4_0 projection needs one to eight rows".into()),
    }
    Ok(())
}

unsafe fn run<const ROWS: usize>(
    input: &[f32],
    weights: &[u8],
    output: &mut [f32],
    columns: usize,
    pool: &ComputePool,
) {
    let width = input.len() / ROWS;
    let stride = weights.len() / columns;
    let out = output.as_mut_ptr();
    pool.compute(|worker, workers| {
        let chunk = columns.div_ceil(workers);
        let start = worker * chunk;
        for col in start..columns.min(start + chunk) {
            let bytes = &weights[col * stride..(col + 1) * stride];
            // Each 18-byte block consumes exactly 32 elements in each
            // input row. Output columns are disjoint across workers.
            let totals = unsafe { dot::<ROWS>(input, bytes, width) };
            for (row, value) in totals.into_iter().enumerate() {
                unsafe { out.add(row * columns + col).write(value) };
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot<const ROWS: usize>(x: &[f32], bytes: &[u8], width: usize) -> [f32; ROWS] {
    use std::arch::aarch64::*;
    let mut totals = [0.0f64; ROWS];
    for (index, block) in bytes.chunks_exact(BYTES).enumerate() {
        let scale = crate::ops::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let codes = vld1q_u8(block.as_ptr().add(2));
        let low = vreinterpretq_s8_u8(vsubq_u8(vandq_u8(codes, vdupq_n_u8(15)), vdupq_n_u8(8)));
        let high = vreinterpretq_s8_u8(vsubq_u8(vshrq_n_u8::<4>(codes), vdupq_n_u8(8)));
        let mut acc = [vdupq_n_f32(0.0); ROWS];
        for (q, half) in [
            vget_low_s8(low),
            vget_high_s8(low),
            vget_low_s8(high),
            vget_high_s8(high),
        ]
        .into_iter()
        .enumerate()
        {
            let weights = vmovl_s8(half);
            let lo = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(weights))), scale);
            let hi = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(weights)), scale);
            for (row, sum) in acc.iter_mut().enumerate() {
                let a = x.as_ptr().add(row * width + index * BLOCK + q * 8);
                *sum = vfmaq_f32(*sum, lo, vld1q_f32(a));
                *sum = vfmaq_f32(*sum, hi, vld1q_f32(a.add(4)));
            }
        }
        for (total, partial) in totals.iter_mut().zip(acc) {
            *total += f64::from(vaddvq_f32(partial));
        }
    }
    totals.map(|v| v as f32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot<const ROWS: usize>(x: &[f32], bytes: &[u8], width: usize) -> [f32; ROWS] {
    use std::arch::x86_64::*;
    let mut totals = [0.0f64; ROWS];
    for (index, block) in bytes.chunks_exact(BYTES).enumerate() {
        let scale = _mm256_set1_ps(crate::ops::f16_to_f32(u16::from_le_bytes([
            block[0], block[1],
        ])));
        let codes = _mm_loadu_si128(block.as_ptr().add(2).cast());
        let unpack = |v| _mm_sub_epi8(_mm_and_si128(v, _mm_set1_epi8(15)), _mm_set1_epi8(8));
        let low = unpack(codes);
        let high = unpack(_mm_srli_epi16::<4>(codes));
        let mut acc = [_mm256_setzero_ps(); ROWS];
        for (i, v) in [
            low,
            _mm_srli_si128::<8>(low),
            high,
            _mm_srli_si128::<8>(high),
        ]
        .into_iter()
        .enumerate()
        {
            let w = _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)));
            for (row, sum) in acc.iter_mut().enumerate() {
                let a = x.as_ptr().add(row * width + index * BLOCK + i * 8);
                *sum = _mm256_fmadd_ps(w, _mm256_loadu_ps(a), *sum);
            }
        }
        for (total, partial) in totals.iter_mut().zip(acc) {
            *total += f64::from(crate::ops::hsum_ps(partial));
        }
    }
    totals.map(|v| v as f32)
}
