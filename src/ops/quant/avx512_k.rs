//! AVX-512 VNNI K-quant dot kernels (Q4_K / Q5_K × Q8_K).
//!
//! Q4_K and Q5_K store unsigned 4/5-bit weights and Q8_K stores signed
//! activations, so `_mm512_dpbusd_epi32` computes the unsigned×signed
//! products directly. The two 256-bit weight groups of one 32-byte chunk
//! (low / high nibble, plus Q5_K's high bit) are concatenated into one zmm
//! register; each 8-lane half is multiplied by its own group scale and the
//! exact integer sum is folded into the shared `kquant_i32_first` order.
//!
//! Both kernels must stay bit-identical to their AVX2 siblings: the float
//! epilogue (`dmin` correction, `d` main term, Q5_K's four FMA class sums
//! and pairwise reduction) is transcribed from `vec_dot_*_avx2` and the
//! parity tests in `kquant_i32_first` pin it against the canonical order.
//!
//! Kept as a test-only probe: on Xeon Silver 4410Y these kernels measured
//! 0.81-0.82x the AVX2 path across all probe shapes (see COMPLETED_NOTES
//! §4.83), so they are deliberately not wired into the dispatch.

#![cfg(target_arch = "x86_64")]

use super::kquant_i32_first::unpack_scales_mins;
use super::{BlockQ8K, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE};

#[inline(always)]
unsafe fn lanes_i32_512(v: std::arch::x86_64::__m512i) -> [i32; 16] {
    let mut lanes = [0i32; 16];
    std::arch::x86_64::_mm512_storeu_si512(
        lanes.as_mut_ptr() as *mut std::arch::x86_64::__m512i,
        v,
    );
    lanes
}

/// The scale vector for two adjacent 32-value groups: low eight i32 lanes
/// get `s0`, high eight get `s1`.
#[inline(always)]
unsafe fn scale_pair(s0: u8, s1: u8) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let lo = _mm512_set1_epi32(i32::from(s0));
    let hi = _mm512_set1_epi32(i32::from(s1));
    _mm512_mask_mov_epi32(lo, 0xFF00, hi)
}

/// The minimum correction, read from the Q8_K block's precomputed sums of
/// sixteen activations. Pairing them gives the sum over one 32-value group;
/// the integer total is identical to the AVX2 `_mm_hadd_epi16` path.
#[inline(always)]
fn minimum_sum(mins: &[u8; 8], bsums: &[i16; 16]) -> i32 {
    let mut sum = 0i32;
    for group in 0..8usize {
        let ab = bsums[group * 2] as i32 + bsums[group * 2 + 1] as i32;
        sum += i32::from(mins[group]) * ab;
    }
    sum
}

/// Q4_K × Q8_K dot product, AVX-512 VNNI.
///
/// # Safety
/// The caller must verify AVX2, FMA, AVX-512F and AVX-512 VNNI support.
#[target_feature(enable = "avx2,fma,avx512f,avx512vnni")]
pub(crate) unsafe fn vec_dot_q4k_q8k_avx512(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let nb = q8k.len();
    let m4 = _mm256_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();
    let mut total = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q4K_SIZE;
        if boff + BLOCK_Q4K_SIZE > q4k_data.len() {
            break;
        }
        let d_raw = u16::from_le_bytes([q4k_data[boff], q4k_data[boff + 1]]);
        let dmin_raw = u16::from_le_bytes([q4k_data[boff + 2], q4k_data[boff + 3]]);
        let d = crate::ops::f16_to_f32(d_raw) * q8k[i].d;
        let dmin = crate::ops::f16_to_f32(dmin_raw) * q8k[i].d;
        let (scales, mins) = unpack_scales_mins(&q4k_data[boff + 4..boff + 16]);

        total -= dmin * minimum_sum(&mins, &q8k[i].bsums) as f32;

        let mut sumi = zero;
        let qs_base = boff + 16;
        let q8_base = q8k[i].qs.as_ptr();
        for j in 0..4usize {
            let packed =
                _mm256_loadu_si256(q4k_data.as_ptr().add(qs_base + j * 32) as *const __m256i);
            let q4l = _mm256_and_si256(packed, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m4);
            let weights = _mm512_inserti64x4(_mm512_castsi256_si512(q4l), q4h, 1);
            let q8 = _mm512_loadu_si512(q8_base.add(j * 64) as *const __m512i);
            let dot = _mm512_dpbusd_epi32(zero, weights, q8);
            let sv = scale_pair(scales[2 * j], scales[2 * j + 1]);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot, sv));
        }

        let main_sum = lanes_i32_512(sumi)
            .into_iter()
            .fold(0i32, |acc, lane| acc.wrapping_add(lane));
        total += d * main_sum as f32;
    }

    total
}

/// Q5_K × Q8_K dot product, AVX-512 VNNI.
///
/// # Safety
/// The caller must verify AVX2, FMA, AVX-512F and AVX-512 VNNI support.
#[target_feature(enable = "avx2,fma,avx512f,avx512vnni")]
pub(crate) unsafe fn vec_dot_q5k_q8k_avx512(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let nb = q8k.len();
    let m4 = _mm256_set1_epi8(0x0f);
    let m16 = _mm256_set1_epi8(16);
    let zero = _mm512_setzero_si512();
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q5K_SIZE;
        if boff + BLOCK_Q5K_SIZE > q5k_data.len() {
            break;
        }
        let d_raw = u16::from_le_bytes([q5k_data[boff], q5k_data[boff + 1]]);
        let dmin_raw = u16::from_le_bytes([q5k_data[boff + 2], q5k_data[boff + 3]]);
        let d = crate::ops::f16_to_f32(d_raw) * q8k[i].d;
        let dmin = -crate::ops::f16_to_f32(dmin_raw) * q8k[i].d;
        let (scales, mins) = unpack_scales_mins(&q5k_data[boff + 4..boff + 16]);

        correction += dmin * minimum_sum(&mins, &q8k[i].bsums) as f32;

        let mut sumi = zero;
        let hbits = _mm256_loadu_si256(q5k_data.as_ptr().add(boff + 16) as *const __m256i);
        let qs_base = boff + 48;
        let q8_base = q8k[i].qs.as_ptr();
        for j in 0..4usize {
            let mask_l = _mm256_set1_epi8((1u8 << (2 * j)) as i8);
            let mask_h = _mm256_set1_epi8((1u8 << (2 * j + 1)) as i8);
            let packed =
                _mm256_loadu_si256(q5k_data.as_ptr().add(qs_base + j * 32) as *const __m256i);
            let q5l_raw = _mm256_and_si256(packed, m4);
            let qh_l = _mm256_and_si256(hbits, mask_l);
            let add_l = _mm256_and_si256(_mm256_cmpeq_epi8(qh_l, mask_l), m16);
            let q5l = _mm256_add_epi8(q5l_raw, add_l);

            let q5h_raw = _mm256_and_si256(_mm256_srli_epi16(packed, 4), m4);
            let qh_h = _mm256_and_si256(hbits, mask_h);
            let add_h = _mm256_and_si256(_mm256_cmpeq_epi8(qh_h, mask_h), m16);
            let q5h = _mm256_add_epi8(q5h_raw, add_h);

            let weights = _mm512_inserti64x4(_mm512_castsi256_si512(q5l), q5h, 1);
            let q8 = _mm512_loadu_si512(q8_base.add(j * 64) as *const __m512i);
            let dot = _mm512_dpbusd_epi32(zero, weights, q8);
            let sv = scale_pair(scales[2 * j], scales[2 * j + 1]);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dot, sv));
        }

        let lanes = lanes_i32_512(sumi);
        for class in 0..4usize {
            let class_sum = lanes[class] + lanes[class + 4] + lanes[class + 8] + lanes[class + 12];
            sums[class] = (class_sum as f32).mul_add(d, sums[class]);
        }
    }

    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::quant::{
        quantize_row_q8_k, vec_dot_q4k_q8k_avx2_direct, vec_dot_q5k_q8k_avx2_direct,
    };

    fn available() -> bool {
        crate::ops::has_avx512_vnni() && crate::ops::has_avx512_fma() && crate::ops::has_avx2_fma()
    }

    fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 33) as u8
            })
            .collect()
    }

    /// Deterministic f16 scale/min bytes in the same usable range as the
    /// `kquant_i32_first` parity tests.
    fn pseudo_random_f16(seed: u64, len: usize) -> Vec<u8> {
        let mut bytes = pseudo_random_bytes(seed, len * 2);
        for pair in bytes.chunks_mut(2) {
            let sign = pair[1] & 0x80;
            let mantissa = pair[1] & 0x03;
            pair[1] = sign | (0x0f << 2) | mantissa;
            pair[0] &= 0xff;
        }
        bytes
    }

    fn activations(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2862933555777941757).wrapping_add(3);
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(2862933555777941757)
                    .wrapping_add(3037000493);
                (((state >> 40) as f32) / 8388608.0) - 1.0
            })
            .collect()
    }

    fn q4k_weights(blocks: usize, seed: u64) -> Vec<u8> {
        let mut v = pseudo_random_f16(seed, blocks * BLOCK_Q4K_SIZE);
        v.truncate(blocks * BLOCK_Q4K_SIZE);
        v
    }

    fn q5k_weights(blocks: usize, seed: u64) -> Vec<u8> {
        let mut v = pseudo_random_f16(seed, blocks * BLOCK_Q5K_SIZE);
        v.truncate(blocks * BLOCK_Q5K_SIZE);
        v
    }

    #[test]
    fn q4k_avx512_matches_avx2_bitwise() {
        if !available() {
            return;
        }
        for seed in 1..6u64 {
            let blocks = 4;
            let weights = q4k_weights(blocks, seed);
            let q8k = quantize_row_q8_k(&activations(seed, blocks * super::super::QK_K));
            let got = unsafe { vec_dot_q4k_q8k_avx512(&weights, &q8k) };
            let want = unsafe { vec_dot_q4k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "Q4_K AVX-512 differs from AVX2 (seed {seed}): {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn q5k_avx512_matches_avx2_bitwise() {
        if !available() {
            return;
        }
        for seed in 1..6u64 {
            let blocks = 4;
            let weights = q5k_weights(blocks, seed);
            let q8k = quantize_row_q8_k(&activations(seed + 100, blocks * super::super::QK_K));
            let got = unsafe { vec_dot_q5k_q8k_avx512(&weights, &q8k) };
            let want = unsafe { vec_dot_q5k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "Q5_K AVX-512 differs from AVX2 (seed {seed}): {got:e} vs {want:e}"
            );
        }
    }

    #[test]
    fn q4k_q5k_avx512_handles_partial_trailing_block() {
        if !available() {
            return;
        }
        let blocks = 3;
        let q8k = quantize_row_q8_k(&activations(42, blocks * super::super::QK_K));
        for (weights, avx512, avx2) in [
            (
                q4k_weights(blocks, 42),
                vec_dot_q4k_q8k_avx512 as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
                vec_dot_q4k_q8k_avx2_direct as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
            ),
            (
                q5k_weights(blocks, 42),
                vec_dot_q5k_q8k_avx512 as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
                vec_dot_q5k_q8k_avx2_direct as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
            ),
        ] {
            let short = &weights[..weights.len() - 7];
            let got = unsafe { avx512(short, &q8k) };
            let want = unsafe { avx2(short, &q8k) };
            assert_eq!(got.to_bits(), want.to_bits());
        }
    }

    #[test]
    #[ignore]
    fn kquant_avx512_perf_probe() {
        if !available() {
            return;
        }
        let shapes = [
            ("qwen3-0.6b", 1024usize, 3072usize),
            ("qwen3-4b", 2560, 9728),
            ("lm-up", 2048, 6144),
        ];
        for (name, n_in, n_out) in shapes {
            let blocks = n_in / super::super::QK_K;
            let mut q4_weight = Vec::with_capacity(n_out * blocks * BLOCK_Q4K_SIZE);
            let mut q5_weight = Vec::with_capacity(n_out * blocks * BLOCK_Q5K_SIZE);
            for row in 0..n_out {
                q4_weight.extend_from_slice(&q4k_weights(blocks, row as u64 + 1));
                q5_weight.extend_from_slice(&q5k_weights(blocks, row as u64 + 7));
            }
            let token_blocks: Vec<BlockQ8K> = (0..32)
                .flat_map(|tok| quantize_row_q8_k(&activations(tok as u64 + 3, n_in)))
                .collect();
            let rows = n_out;
            let repeats = if n_in * n_out >= 4_000_000 { 2 } else { 5 };

            for (label, weight, block_size, avx2, avx512) in [
                (
                    "Q4_K",
                    &q4_weight,
                    BLOCK_Q4K_SIZE,
                    vec_dot_q4k_q8k_avx2_direct as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
                    vec_dot_q4k_q8k_avx512 as unsafe fn(&[u8], &[BlockQ8K]) -> f32,
                ),
                (
                    "Q5_K",
                    &q5_weight,
                    BLOCK_Q5K_SIZE,
                    vec_dot_q5k_q8k_avx2_direct,
                    vec_dot_q5k_q8k_avx512,
                ),
            ] {
                let row_bytes = blocks * block_size;
                for tokens in [1usize, 8usize] {
                    let mut out_avx2 = vec![0.0f32; rows];
                    let mut out_avx512 = vec![0.0f32; rows];
                    let run = |dot: unsafe fn(&[u8], &[BlockQ8K]) -> f32, out: &mut [f32]| {
                        for tok in 0..tokens {
                            let q8 = &token_blocks[tok * blocks..(tok + 1) * blocks];
                            for row in 0..rows {
                                let w = &weight[row * row_bytes..(row + 1) * row_bytes];
                                out[row] = unsafe { dot(w, q8) };
                            }
                        }
                    };
                    run(avx2, &mut out_avx2);
                    run(avx512, &mut out_avx512);
                    for (row, (a, b)) in out_avx2.iter().zip(out_avx512.iter()).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{label} {name} row {row}");
                    }
                    let t0 = std::time::Instant::now();
                    for _ in 0..repeats {
                        run(avx2, &mut out_avx2);
                    }
                    let avx2_ms = t0.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
                    let t1 = std::time::Instant::now();
                    for _ in 0..repeats {
                        run(avx512, &mut out_avx512);
                    }
                    let avx512_ms = t1.elapsed().as_secs_f64() * 1000.0 / repeats as f64;
                    eprintln!(
                        "{label} {name} {n_in}x{n_out} tok={tokens}: avx2 {avx2_ms:.2} ms, avx512 {avx512_ms:.2} ms, speedup {:.2}x",
                        avx2_ms / avx512_ms
                    );
                }
            }
        }
    }
}
