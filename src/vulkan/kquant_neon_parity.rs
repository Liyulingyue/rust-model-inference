//! The arithmetic the aarch64 K-quant tiled shader performs, simulated on the
//! CPU.
//!
//! # Why this file exists
//!
//! The K-quant tiled DP4A shaders transcribe a **CPU** kernel bit for bit, and
//! the CPU kernel is not the same everywhere:
//!
//! * on x86 the Q4_K/Q5_K dot products go through the AVX2 kernels
//!   (`vec_dot_q4k_q8k_avx2`), which keep eight F32 lane accumulators and
//!   reduce them with a wide-pair tree;
//! * on aarch64 they go through the NEON kernels (`vec_dot_q4k_q8k_neon`), which
//!   keep **one** F32 accumulator per output and add two terms per block.
//!
//! One shader cannot match both, so aarch64 needs its own transcription. The
//! two structures are easy to confuse and impossible to review by eye -- they
//! differ in the *order* of the F32 operations, which is exactly what a bit
//! comparison sees.
//!
//! So the arithmetic is written out here in Rust, exactly as the shader
//! performs it, and compared against the CPU kernel that the shader has to
//! match. When the two agree bit for bit on random data, the shader has the
//! same arithmetic; the remaining difference (the GPU's own rounding of the
//! same operations) is what the device test covers.
//!
//! This module needs no device and no GPU feature: it is pure arithmetic.

use crate::ops::quant::{BlockQ8K, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE};

/// The dot product of four packed nibbles and four activations: the scalar
/// form of `dotPacked4x8EXT(packed, activations, 0u)`.
#[inline]
fn dot4(packed: u32, activations: &[i8]) -> i32 {
    let mut sum = 0i32;
    for m in 0..4 {
        let nibble = ((packed >> (8 * m)) & 0xff) as u8;
        sum += i32::from(nibble) * i32::from(activations[m]);
    }
    sum
}

/// The 12 packed scale/min bytes of a K-quant super-block, unpacked into the
/// eight scales and the eight minimums.
///
/// This is the `kmask` surgery both the AVX2 and the NEON kernels perform, and
/// it is the same for Q4_K and Q5_K: six bits per value, eight scales then
/// eight minimums.
fn unpack_scales_mins(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut utmp = [0u32; 4];
    for (index, chunk) in utmp.iter_mut().take(3).enumerate() {
        *chunk = u32::from_le_bytes([
            packed[index * 4],
            packed[index * 4 + 1],
            packed[index * 4 + 2],
            packed[index * 4 + 3],
        ]);
    }
    utmp[3] = ((utmp[2] >> 4) & 0x0f0f_0f0f) | (((utmp[1] >> 6) & 0x0303_0303) << 4);
    let uaux = utmp[1] & 0x3f3f_3f3f;
    utmp[1] = (utmp[2] & 0x0f0f_0f0f) | (((utmp[0] >> 6) & 0x0303_0303) << 4);
    utmp[2] = uaux;
    utmp[0] &= 0x3f3f_3f3f;

    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for index in 0..4 {
        scales[index] = (utmp[0] >> (8 * index)) as u8;
        scales[index + 4] = (utmp[1] >> (8 * index)) as u8;
        mins[index] = (utmp[2] >> (8 * index)) as u8;
        mins[index + 4] = (utmp[3] >> (8 * index)) as u8;
    }
    (scales, mins)
}

/// The sum of the activations of one 32-value group of a Q8_K block.
///
/// The NEON kernel reads the minimum correction off the Q8_K block's
/// `bsums` (sixteen sums of sixteen activations each); the shader folds the
/// same sixteen sums into eight sums of thirty-two activations, which is the
/// same set of products in a different grouping.
fn activation_group_sum(q8k: &BlockQ8K, group: usize) -> i32 {
    let mut sum = 0i32;
    for value in &q8k.qs[group * 32..group * 32 + 32] {
        sum += i32::from(*value);
    }
    sum
}

/// The Q4_K dot the aarch64 tiled shader computes.
///
/// The NEON kernel keeps one F32 accumulator and, per super-block, subtracts
/// the minimum correction and then adds the main term:
///
/// ```text
/// total -= dmin * min_sum
/// total += d    * main_sum
/// ```
///
/// Both products are separate multiplications and separate additions -- no
/// fused multiply-add, because the CPU kernel does not use one either.
pub(crate) fn q4_k_neon_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q4K_SIZE;
        if offset + BLOCK_Q4K_SIZE > weight.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([weight[offset], weight[offset + 1]]))
            * block.d;
        let dmin =
            crate::ops::f16_to_f32(u16::from_le_bytes([weight[offset + 2], weight[offset + 3]]))
                * block.d;
        let mut packed = [0u8; 12];
        packed.copy_from_slice(&weight[offset + 4..offset + 16]);
        let (scales, mins) = unpack_scales_mins(&packed);

        // Eight lanes, one per four-value word of a chunk. The lane sums are
        // integers, so folding the scales in before the sum is exact and the
        // same as scaling afterwards.
        let mut lane_sums = [0i32; 8];
        for chunk in 0..4usize {
            for word in 0..8usize {
                let base = offset + 16 + chunk * 32 + word * 4;
                let packed_word = u32::from_le_bytes([
                    weight[base],
                    weight[base + 1],
                    weight[base + 2],
                    weight[base + 3],
                ]);
                let packed_low = packed_word & 0x0f0f_0f0f;
                let packed_high = (packed_word >> 4) & 0x0f0f_0f0f;
                let low = &block.qs[chunk * 64 + word * 4..chunk * 64 + word * 4 + 4];
                let high = &block.qs[chunk * 64 + 32 + word * 4..chunk * 64 + 32 + word * 4 + 4];
                let dot_low = dot4(packed_low, low);
                let dot_high = dot4(packed_high, high);
                lane_sums[word] += i32::from(scales[chunk * 2]) * dot_low
                    + i32::from(scales[chunk * 2 + 1]) * dot_high;
            }
        }
        let main_sum: i32 = lane_sums.iter().sum();

        let mut min_sum = 0i32;
        for pair in 0..4usize {
            min_sum += i32::from(mins[pair * 2]) * activation_group_sum(block, pair * 2)
                + i32::from(mins[pair * 2 + 1]) * activation_group_sum(block, pair * 2 + 1);
        }

        total -= dmin * min_sum as f32;
        total += d * main_sum as f32;
    }
    total
}

/// The Q5_K dot the aarch64 tiled shader computes.
///
/// The NEON kernel keeps four F32 accumulators (one per position class inside
/// a 32-value group) plus a separate correction accumulator:
///
/// ```text
/// sums[i]      = fma(class_sum[i], d, sums[i])
/// correction  += dmin * min_sum
/// result       = correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
/// ```
///
/// The lane sums are integers, so the four position classes are
/// `lane_sums[i] + lane_sums[i + 4]` -- the shader's four-value lanes pair up
/// exactly the way the NEON kernel's four lanes do.
pub(crate) fn q5_k_neon_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q5K_SIZE;
        if offset + BLOCK_Q5K_SIZE > weight.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([weight[offset], weight[offset + 1]]))
            * block.d;
        let dmin =
            -crate::ops::f16_to_f32(u16::from_le_bytes([weight[offset + 2], weight[offset + 3]]))
                * block.d;
        let mut packed = [0u8; 12];
        packed.copy_from_slice(&weight[offset + 4..offset + 16]);
        let (scales, mins) = unpack_scales_mins(&packed);

        let mut lane_sums = [0i32; 8];
        for chunk in 0..4usize {
            for word in 0..8usize {
                let base = offset + 48 + chunk * 32 + word * 4;
                let packed_word = u32::from_le_bytes([
                    weight[base],
                    weight[base + 1],
                    weight[base + 2],
                    weight[base + 3],
                ]);
                let high_bits_base = offset + 16 + word * 4;
                let high_bits = u32::from_le_bytes([
                    weight[high_bits_base],
                    weight[high_bits_base + 1],
                    weight[high_bits_base + 2],
                    weight[high_bits_base + 3],
                ]);
                let mut packed_low = 0u32;
                let mut packed_high = 0u32;
                for byte in 0..4usize {
                    let value = (packed_word >> (8 * byte)) & 0xff;
                    let high = (high_bits >> (8 * byte)) & 0xff;
                    let low_bit = (high >> (2 * chunk)) & 1;
                    let high_bit = (high >> (2 * chunk + 1)) & 1;
                    packed_low |= (value & 0xf | low_bit << 4) << (8 * byte);
                    packed_high |= ((value >> 4) & 0xf | high_bit << 4) << (8 * byte);
                }
                let low = &block.qs[chunk * 64 + word * 4..chunk * 64 + word * 4 + 4];
                let high = &block.qs[chunk * 64 + 32 + word * 4..chunk * 64 + 32 + word * 4 + 4];
                let dot_low = dot4(packed_low, low);
                let dot_high = dot4(packed_high, high);
                lane_sums[word] += i32::from(scales[chunk * 2]) * dot_low
                    + i32::from(scales[chunk * 2 + 1]) * dot_high;
            }
        }

        let mut min_sum = 0i32;
        for pair in 0..4usize {
            min_sum += i32::from(mins[pair * 2]) * activation_group_sum(block, pair * 2)
                + i32::from(mins[pair * 2 + 1]) * activation_group_sum(block, pair * 2 + 1);
        }

        for class in 0..4usize {
            let class_sum = lane_sums[class] + lane_sums[class + 4];
            // The NEON kernel uses a fused multiply-add here, so the shader
            // has to use one too: a separate multiply and add would round
            // twice and drift.
            sums[class] = (class_sum as f32).mul_add(d, sums[class]);
        }
        correction += dmin * min_sum as f32;
    }
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

#[cfg(test)]
mod tests {
    use super::{q4_k_neon_shader_dot, q5_k_neon_shader_dot};
    use crate::ops::quant::{neon_k, quantize_row_q8_k, BlockQ8K};

    /// A deterministic pseudo-random byte stream: the tests must not depend on
    /// a random-number generator's seed.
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

    /// The Q4_K shader arithmetic has to agree with the aarch64 CPU kernel
    /// bit for bit.
    ///
    /// The CPU kernel is the one `vec_dot_q4k_q8k` dispatches to on aarch64
    /// (the NEON one), so this is the comparison the aarch64 shader has to
    /// pass.
    #[test]
    fn q4_k_shader_arithmetic_matches_the_neon_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = unsafe { neon_k::vec_dot_q4k_q8k_neon(&weights, &q8k) };
            let actual = q4_k_neon_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q4_K shader arithmetic differs from the NEON kernel (seed {seed}): \
                 shader={actual:e} cpu={expected:e}"
            );
        }
    }

    /// The Q5_K shader arithmetic has to agree with the aarch64 CPU kernel
    /// bit for bit.
    #[test]
    fn q5_k_shader_arithmetic_matches_the_neon_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = unsafe { neon_k::vec_dot_q5k_q8k_neon(&weights, &q8k) };
            let actual = q5_k_neon_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q5_K shader arithmetic differs from the NEON kernel (seed {seed}): \
                 shader={actual:e} cpu={expected:e}"
            );
        }
    }
}
