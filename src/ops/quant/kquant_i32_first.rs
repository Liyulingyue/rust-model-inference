//! The shared K-quant dot-product order: the integers first, then one
//! multiply-add per super-block.
//!
//! # Why this order
//!
//! The Q4_K and Q5_K dot products have three implementations in this
//! repository -- the scalar one, the AVX2 one and the NEON one -- and until
//! now they did not agree bit for bit, because each of them chose its own
//! float reduction:
//!
//! * the **scalar** kernel keeps one F32 accumulator per group, accumulates
//!   across the super-blocks and adds the eight accumulators at the very end.
//!   It is the one that matches llama.cpp, and it stays that way: the scalar
//!   path has nothing to gain from a different order, so being the reference
//!   costs it nothing.
//! * the **AVX2** kernel keeps eight F32 lanes, each mixing the eight groups
//!   of a super-block, and reduces them with `hsum_ps`'s wide-pair tree.
//! * the **NEON** kernel sums the eight groups in **integers** first -- the
//!   integer part is exact, so the sum is order-independent -- and then does
//!   one multiply-add per super-block.
//!
//! The NEON order is the one worth sharing: it is independent of the SIMD
//! width (the integer sum is exact, so any width computes the same bits), it
//! rounds once per super-block instead of once per lane, and therefore it is
//! the only one of the three that a GPU shader can reproduce as well.
//!
//! So this module defines that order in plain Rust, and everything else
//! checks against it:
//!
//! * `vec_dot_q4k_q8k_avx2` / `vec_dot_q5k_q8k_avx2` (x86) implement it;
//! * `neon_k::vec_dot_q4k_q8k_neon` / `vec_dot_q5k_q8k_neon` (aarch64) already
//!   do;
//! * the Vulkan K-quant shaders transcribe it, and
//!   `src/vulkan/kquant_parity.rs` simulates them and checks them against
//!   these functions.
//!
//! The order in one sentence: **per super-block, the eight groups' scaled
//! products are summed exactly in integers, and the result is multiplied by
//! the block's scale and added to the running total -- with the minimum
//! correction subtracted first, as its own separately rounded operation.**
//!
//! # The remaining K-quants
//!
//! TODO-081 extends the same contract to Q2_K, Q3_K and Q6_K. For Q4_K,
//! Q5_K and Q6_K the canonical order is the production aarch64 kernel's,
//! because that is the order the GPU shaders reproduce for `gpu == cpu` to
//! hold bit for bit. Q2_K has no NEON kernel, so its scalar kernel is the
//! reference. Q3_K's scalar, AVX2, Vulkan and default aarch64 NEON kernels
//! share the scalar order. An opt-in aarch64 dotprod fast path
//! (`RMI_Q3K_NEON_DOTPROD=1`) follows llama.cpp's ARM grouping and differs by
//! at most one ULP in the float epilogue (inside the lossy contract, not a
//! bitwise match).
//!
//! * **Q2_K** has no NEON kernel: aarch64 runs the scalar kernel, so that
//!   kernel's float order is the canonical order. Its integer part is not a
//!   plain dot product either -- it is eight separately-scaled sub-block
//!   sums that the scalar kernel rounds one by one -- so there is nothing to
//!   factor into this module: the scalar kernel *is* the reference, and the
//!   AVX2 kernel and the Vulkan shader transcribe it.
//! * **Q3_K** keeps the scalar order in the scalar, AVX2, Vulkan and default
//!   aarch64 NEON implementations. Setting `RMI_Q3K_NEON_DOTPROD=1` selects
//!   the opt-in dotprod fast path (`neon_k::vec_dot_q3k_q8k_neon_dotprod`),
//!   which follows llama.cpp's ARM grouping: it applies the signed scale per
//!   16-element span, sums the scaled products exactly in integers, and
//!   rounds once per block. That differs from the scalar order by at most one
//!   ULP in the float epilogue (pinned by
//!   `q3k_neon_dotprod_matches_scalar_within_rounding`), which is inside the
//!   lossy K-quant contract rather than a bitwise match.
//! * **Q6_K** is like Q4_K and Q5_K: its production aarch64 kernel
//!   (`neon_k::vec_dot_q6k_q8k_neon`) sums each group's products in
//!   integers and rounds once per super-block with one fused multiply-add
//!   per lane. That order is written out below as
//!   [`vec_dot_q6k_q8k_i32_first`], and the AVX2 kernel and the Vulkan
//!   shader transcribe it.

use crate::ops::quant::{BlockQ8K, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE};

/// The eight scales and the eight minimums of a K-quant super-block.
///
/// Both formats pack them the same way: six bits per value, eight scales
/// then eight minimums, in twelve bytes.
#[inline(always)]
pub(crate) fn unpack_scales_mins(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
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

/// The minimum correction of one super-block: the sum over the eight groups
/// of the group's minimum times the sum of the block's activations over that
/// group's thirty-two values.
///
/// The NEON kernel reads the same products off the Q8_K block's `bsums`
/// (sixteen sums of sixteen activations); grouping them by two gives the
/// same integer.
fn minimum_sum(mins: &[u8; 8], block: &BlockQ8K) -> i32 {
    let mut sum = 0i32;
    for (group, minimum) in mins.iter().enumerate() {
        let activations: i32 = block.qs[group * 32..group * 32 + 32]
            .iter()
            .map(|value| i32::from(*value))
            .sum();
        sum += i32::from(*minimum) * activations;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::{vec_dot_q4k_q8k_i32_first, vec_dot_q5k_q8k_i32_first, vec_dot_q6k_q8k_i32_first};
    use crate::ops::quant::{quantize_row_q8_k, BlockQ8K};

    /// A deterministic pseudo-random byte stream.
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

    /// A deterministic pseudo-random stream of f16 values in a **usable**
    /// range, as the two bytes of a K-quant block's scale or minimum.
    ///
    /// The raw byte stream cannot be used: half of the 65536 f16 bit
    /// patterns are inf or NaN, and the rest span 2^-24 to 2^15, so a block
    /// built from it overflows the dot product and the result is NaN --
    /// which says nothing about the reduction order. The exponent is
    /// therefore pinned to a middle range: the value is finite, and small
    /// enough that the product with the activation scale stays in range.
    fn pseudo_random_f16(seed: u64, len: usize) -> Vec<u8> {
        let mut bytes = pseudo_random_bytes(seed, len * 2);
        for pair in bytes.chunks_mut(2) {
            // The f16 layout is sign(1) exponent(5) mantissa(10). The
            // exponent 15 is the one of 1.0; keeping it in 13..=17 puts the
            // value between 2^-2 and 2^3.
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

    /// The NEON kernel already implements the shared order, so the reference
    /// has to agree with it bit for bit. That is what makes the reference
    /// usable as the definition of the order: it is not a new invention, it
    /// is the existing aarch64 kernel written out in plain Rust.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_reference_matches_the_neon_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected =
                unsafe { crate::ops::quant::neon_k::vec_dot_q4k_q8k_neon(&weights, &q8k) };
            let actual = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q4_K reference differs from the NEON kernel (seed {seed}): \
                 reference={actual:e} neon={expected:e}"
            );
        }
    }

    /// The AVX2 kernel has to agree with the reference bit for bit too.
    ///
    /// This is the x86 half of the same contract. The AVX2 kernel used to
    /// keep eight F32 lane accumulators and reduce them with a wide-pair
    /// tree, which is a different number from the reference; it now sums the
    /// eight integer lanes first and rounds once per super-block, so the two
    /// agree bit for bit.
    ///
    /// The test is skipped when the machine has no AVX2, because the kernel
    /// is then not the one the dispatch would pick.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q4k_avx2_matches_the_i32_first_order() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let actual = unsafe { crate::ops::quant::vec_dot_q4k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q4_K AVX2 kernel differs from the shared order (seed {seed}): \
                 avx2={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for Q5_K.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q5k_avx2_matches_the_i32_first_order() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let actual = unsafe { crate::ops::quant::vec_dot_q5k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q5_K AVX2 kernel differs from the shared order (seed {seed}): \
                 avx2={actual:e} reference={expected:e}"
            );
        }
    }

    /// The shared order has to be **correct**, not just self-consistent: it
    /// has to agree with the scalar kernel -- the one that matches
    /// llama.cpp -- to within the accumulation error.
    ///
    /// The two do not agree bit for bit, and they are not meant to: the
    /// scalar kernel keeps one F32 accumulator per group and adds the eight
    /// at the very end, while the shared order sums the integers first and
    /// rounds once per super-block. The difference is the last bits of a
    /// float sum, so the two have to agree to a few ULP, not exactly.
    ///
    /// This is the check that the shared order is not off by a factor: a
    /// wrong scale or a wrong grouping shows up here as a large relative
    /// error, and a bit-for-bit comparison with the NEON kernel would not
    /// catch it (it would only say "the reference agrees with itself").
    #[test]
    fn q4k_shared_order_is_close_to_the_scalar_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = crate::ops::quant::vec_dot_q4k_q8k_scalar(&weights, &q8k);
            let actual = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let relative = (actual - expected).abs() / expected.abs().max(1e-3);
            assert!(
                relative < 1e-3,
                "the shared Q4_K order differs from the scalar kernel by {relative:e} \
                 (seed {seed}): shared={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The same for Q5_K.
    #[test]
    fn q5k_shared_order_is_close_to_the_scalar_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = crate::ops::quant::vec_dot_q5k_q8k_scalar(&weights, &q8k);
            let actual = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let relative = (actual - expected).abs() / expected.abs().max(1e-3);
            assert!(
                relative < 1e-3,
                "the shared Q5_K order differs from the scalar kernel by {relative:e} \
                 (seed {seed}): shared={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The same for Q5_K.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q5k_reference_matches_the_neon_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected =
                unsafe { crate::ops::quant::neon_k::vec_dot_q5k_q8k_neon(&weights, &q8k) };
            let actual = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q5_K reference differs from the NEON kernel (seed {seed}): \
                 reference={actual:e} neon={expected:e}"
            );
        }
    }

    /// The Q6_K reference has to agree with the dotprod NEON kernel bit for
    /// bit: the reference is that kernel written out, so this is the check
    /// that the transcription is faithful. It can only run on aarch64.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q6k_reference_matches_the_neon_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 200, 210 * 4);
            let input = activations(seed + 200, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected =
                unsafe { crate::ops::quant::neon_k::vec_dot_q6k_q8k_neon(&weights, &q8k) };
            let actual = vec_dot_q6k_q8k_i32_first(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q6_K reference differs from the NEON kernel (seed {seed}): \
                 reference={actual:e} neon={expected:e}"
            );
        }
    }

    /// The Q6_K AVX2 kernel has to agree with the reference bit for bit as
    /// well -- this is the x86 half of the contract, and the shader's
    /// transcribed order keeps the GPU in the same bit-for-bit family.
    ///
    /// The test is skipped when the machine has no AVX2, because the kernel
    /// is then not the one the dispatch would pick.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q6k_avx2_matches_the_i32_first_order() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 200, 210 * 4);
            let input = activations(seed + 200, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q6k_q8k_i32_first(&weights, &q8k);
            let actual = unsafe { crate::ops::quant::vec_dot_q6k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q6_K AVX2 kernel differs from the shared order (seed {seed}): \
                 avx2={actual:e} reference={expected:e}"
            );
        }
    }

    /// The shared Q6_K order has to be correct, not just self-consistent:
    /// it has to agree with the scalar kernel -- the one that matches
    /// llama.cpp -- to within the accumulation error. The scalar kernel
    /// keeps eight F32 accumulators and adds plain (unfused) terms, so the
    /// two agree to a few ULP, not exactly.
    #[test]
    fn q6k_shared_order_is_close_to_the_scalar_kernel() {
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 200, 210 * 4);
            let input = activations(seed + 200, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = crate::ops::quant::vec_dot_q6k_q8k_scalar(&weights, &q8k);
            let actual = vec_dot_q6k_q8k_i32_first(&weights, &q8k);
            let relative = (actual - expected).abs() / expected.abs().max(1e-3);
            assert!(
                relative < 1e-3,
                "the shared Q6_K order differs from the scalar kernel by {relative:e} \
                 (seed {seed}): shared={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The Q2_K canonical order is the scalar kernel's: aarch64 runs that
    /// kernel, so the AVX2 one has to agree with it bit for bit for the
    /// `gpu == cpu` check to hold on every machine. The scalar kernel
    /// rounds eight separately-scaled sub-block sums one by one, so a
    /// lane-regrouped AVX2 reduction -- which this kernel used to be --
    /// drifts on the last bits.
    ///
    /// The test is skipped when the machine has no AVX2, because the kernel
    /// is then not the one the dispatch would pick.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q2k_avx2_matches_the_scalar_order() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 300, 84 * 4);
            let input = activations(seed + 300, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = crate::ops::quant::vec_dot_q2k_q8k_scalar(&weights, &q8k);
            let actual = unsafe { crate::ops::quant::vec_dot_q2k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q2_K AVX2 kernel differs from the scalar order (seed {seed}): \
                 avx2={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The same for Q3_K: the canonical order is the scalar kernel's.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q3k_avx2_matches_the_scalar_order() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 400, 110 * 4);
            let input = activations(seed + 400, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = crate::ops::quant::vec_dot_q3k_q8k_scalar(&weights, &q8k);
            let actual = unsafe { crate::ops::quant::vec_dot_q3k_q8k_avx2_direct(&weights, &q8k) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "the Q3_K AVX2 kernel differs from the scalar order (seed {seed}): \
                 avx2={actual:e} scalar={expected:e}"
            );
        }
    }
}
/// The Q4_K dot product in the shared order.
///
/// Per super-block: the eight groups' scaled products are summed exactly in
/// integers, the minimum correction is subtracted as its own rounded
/// operation, and the main term is added as another one.
pub(crate) fn vec_dot_q4k_q8k_i32_first(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q4K_SIZE;
        if offset + BLOCK_Q4K_SIZE > q4k_data.len() {
            break;
        }
        let d =
            crate::ops::f16_to_f32(u16::from_le_bytes([q4k_data[offset], q4k_data[offset + 1]]))
                * block.d;
        let dmin = crate::ops::f16_to_f32(u16::from_le_bytes([
            q4k_data[offset + 2],
            q4k_data[offset + 3],
        ])) * block.d;
        let (scales, mins) = unpack_scales_mins(&q4k_data[offset + 4..offset + 16]);

        // The eight groups: group g is the low (even g) or the high (odd g)
        // nibble stream of chunk g/2, and it pairs with the activations
        // [32g, 32g+32).
        let mut main_sum = 0i32;
        for group in 0..8usize {
            let chunk = group / 2;
            let high = group % 2 == 1;
            let mut group_sum = 0i32;
            for word in 0..8usize {
                let base = offset + 16 + chunk * 32 + word * 4;
                let packed = u32::from_le_bytes([
                    q4k_data[base],
                    q4k_data[base + 1],
                    q4k_data[base + 2],
                    q4k_data[base + 3],
                ]);
                let nibbles = if high {
                    (packed >> 4) & 0x0f0f_0f0f
                } else {
                    packed & 0x0f0f_0f0f
                };
                let activation = &block.qs[group * 32 + word * 4..group * 32 + word * 4 + 4];
                for byte in 0..4usize {
                    let nibble = ((nibbles >> (8 * byte)) & 0xff) as u8;
                    group_sum += i32::from(nibble) * i32::from(activation[byte]);
                }
            }
            main_sum += i32::from(scales[group]) * group_sum;
        }

        total -= dmin * minimum_sum(&mins, block) as f32;
        total += d * main_sum as f32;
    }
    total
}

/// The Q5_K dot product in the shared order.
///
/// Q5_K adds the fifth bit: the value is the four-bit nibble plus sixteen
/// whenever the matching bit of the block's `qh` array is set. The `qh` array
/// holds one bit per value, so byte m of `qh` carries the high bits of the
/// four values that byte m feeds.
///
/// The four position classes are the NEON kernel's: class `i` covers the
/// positions `{4i..4i+4}` and `{16+4i..16+4i+4}` of a group, so the class of
/// the position `p` is `(p % 16) / 4`.
pub(crate) fn vec_dot_q5k_q8k_i32_first(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q5K_SIZE;
        if offset + BLOCK_Q5K_SIZE > q5k_data.len() {
            break;
        }
        let d =
            crate::ops::f16_to_f32(u16::from_le_bytes([q5k_data[offset], q5k_data[offset + 1]]))
                * block.d;
        // The correction is negative: the NEON kernel adds it to a separate
        // accumulator and the result is `correction + main`.
        let dmin = -crate::ops::f16_to_f32(u16::from_le_bytes([
            q5k_data[offset + 2],
            q5k_data[offset + 3],
        ])) * block.d;
        let (scales, mins) = unpack_scales_mins(&q5k_data[offset + 4..offset + 16]);

        let mut class_sums = [0i32; 4];
        for group in 0..8usize {
            let chunk = group / 2;
            let high = group % 2 == 1;
            let mut class_dots = [0i32; 4];
            for word in 0..8usize {
                let base = offset + 48 + chunk * 32 + word * 4;
                let packed = u32::from_le_bytes([
                    q5k_data[base],
                    q5k_data[base + 1],
                    q5k_data[base + 2],
                    q5k_data[base + 3],
                ]);
                let high_bits_base = offset + 16 + word * 4;
                let high_bits = u32::from_le_bytes([
                    q5k_data[high_bits_base],
                    q5k_data[high_bits_base + 1],
                    q5k_data[high_bits_base + 2],
                    q5k_data[high_bits_base + 3],
                ]);
                for byte in 0..4usize {
                    let value = ((packed >> (8 * byte)) & 0xff) as u8;
                    let qh = ((high_bits >> (8 * byte)) & 0xff) as u8;
                    let nibble = if high { value >> 4 } else { value & 0xf };
                    let fifth = (qh >> group) & 1;
                    let weight = nibble + fifth * 16;
                    let position = word * 4 + byte;
                    let class = (position % 16) / 4;
                    let activation = block.qs[group * 32 + position];
                    class_dots[class] += i32::from(weight) * i32::from(activation);
                }
            }
            for (class, dot) in class_dots.iter().enumerate() {
                class_sums[class] += i32::from(scales[group]) * dot;
            }
        }

        for (class, sum) in class_sums.iter().enumerate() {
            // The NEON kernel uses a fused multiply-add for the main term.
            sums[class] = (*sum as f32).mul_add(d, sums[class]);
        }
        // The correction is a plain multiplication and a plain addition on the
        // CPU side, so it must not be fused.
        correction += dmin * minimum_sum(&mins, block) as f32;
    }
    // The pairwise tree `vaddvq_f32` performs over the four classes.
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

/// The Q6_K dot product in the shared order.
///
/// This is `neon_k::vec_dot_q6k_q8k_neon` written out in plain Rust: the
/// production aarch64 kernel, which the AVX2 kernel and the Vulkan shader
/// have to match bit for bit.
///
/// Per super-block, each of the eight groups (two chunks of four) splits
/// into two sixteen-element spans, and each span's products are summed into
/// one of **four integer lanes** -- lane `l` collects the elements at
/// positions `4l..4l+3` of every span, exactly like one `vdotq_s32` lane.
/// The span's dot is scaled by its own scale byte (`8c + 2g + h`), all
/// thirty-two span dots are added into the lanes exactly, and the four lanes
/// are then converted to F32 and folded into four running accumulators with
/// one fused multiply-add each. The final reduction is the pairwise tree
/// `vaddvq_f32` performs.
///
/// The weight decode: element `128c + 32g + 16h + j` is the low (g < 2) or
/// high (g >= 2) nibble of `ql[64c + 32*(g&1) + 16h + j]`, plus the pair
/// bits `(qh[32c + 16h + j] >> 2g) & 3` shifted up by four, minus 32.
pub(crate) fn vec_dot_q6k_q8k_i32_first(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q6K_SIZE;
        if offset + BLOCK_Q6K_SIZE > q6k_data.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([
            q6k_data[offset + 208],
            q6k_data[offset + 209],
        ])) * block.d;
        let scales = &q6k_data[offset + 192..offset + 208];

        let mut lanes = [0i32; 4];
        for chunk in 0..2usize {
            for group in 0..4usize {
                let high_nibble = group >= 2;
                let ql_offset = 32 * (group & 1);
                for span in 0..2usize {
                    let scale = i32::from(scales[chunk * 8 + group * 2 + span] as i8);
                    let mut span_dot = [0i32; 4];
                    for j in 0..16usize {
                        let element = chunk * 128 + group * 32 + span * 16 + j;
                        let ql_byte = q6k_data[offset + chunk * 64 + ql_offset + span * 16 + j];
                        let nibble = if high_nibble {
                            ql_byte >> 4
                        } else {
                            ql_byte & 0x0f
                        };
                        let qh_byte = q6k_data[offset + 128 + chunk * 32 + span * 16 + j];
                        let pair = (qh_byte >> (2 * group)) & 0x03;
                        let weight = i32::from(nibble | (pair << 4)) - 32;
                        span_dot[j / 4] += weight * i32::from(block.qs[element]);
                    }
                    for (lane, dot) in span_dot.iter().enumerate() {
                        lanes[lane] += scale * dot;
                    }
                }
            }
        }

        // One fused multiply-add per lane per super-block, like
        // `vfmaq_n_f32` in the NEON kernel: a separate multiply and add
        // would round twice and drift.
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum = (lanes[lane] as f32).mul_add(d, *sum);
        }
    }

    // The pairwise tree `vaddvq_f32` performs over the four lanes.
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}
