//! The arithmetic the K-quant shaders perform, simulated on the CPU.
//!
//! # Why this file exists
//!
//! The K-quant shaders transcribe a **CPU** kernel bit for bit, and the
//! transcription is easy to get wrong: what differs between the
//! implementations is the *order* of the F32 operations, which is exactly
//! what a bit comparison sees and exactly what a code review cannot check by
//! eye.
//!
//! So the arithmetic is written out here in Rust, exactly as the shader
//! performs it, and compared against the shared-order reference
//! (`crate::ops::quant::kquant_i32_first`). That reference is the executable
//! definition of the order: every architecture's CPU kernel implements it, so
//! a shader that matches the reference matches the CPU everywhere.
//!
//! All six Q4_K / Q5_K shaders are transcribed here:
//!
//! * `q4_k_matmul.comp` -- the default row kernel, rows >= 2 -- and
//!   `q4_k_matmul_cooperative.comp` -- rows = 1, the resident-decode path;
//!   `record_linear_dispatch` swaps it in, expert dispatches stay on the
//!   row kernel -- keep one F32 accumulator and fold the two terms of a
//!   super-block into it, minimum correction first;
//! * `q5_k_matmul.comp` / `q5_k_matmul_cooperative.comp` (same dispatch)
//!   keep four F32 accumulators -- one per position class inside a
//!   32-value group -- plus a separate correction accumulator;
//! * the tiled DP4A pair `q4_k_matmul_tiled_dp4a.comp` /
//!   `q5_k_matmul_tiled_dp4a.comp` (`RMI_GPU_KQUANT_TILED=1`, off by
//!   default): the Q4_K variant folds the two terms of a super-block into
//!   one per-token accumulator, the Q5_K variant keeps the four class
//!   accumulators plus a correction accumulator.
//!
//! The row and cooperative transcriptions deliberately mirror their
//! shaders' own integer groupings -- per-element scale folding vs
//! dot-then-scale, byte-level scale surgery vs the CPU kernel's `kmask`
//! shuffle -- so an edit to any one shader has to be mirrored in its own
//! transcription and is then validated against the shared order. The
//! integer groupings are all exact (integer sums are order-independent),
//! so only a wrong value or a wrong float order can show up here.
//!
//! Since the shared-order unification the Q4_K / Q5_K shaders have a
//! single form: the integer lanes are summed exactly before the float part
//! sees them, so there is no NEON / portable mode axis left to simulate
//! for these formats. The remaining mode split lives in the Q2_K / Q3_K /
//! Q6_K shaders, which do not follow the shared order yet.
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
/// This is the `kmask` surgery the CPU kernels perform, and it is the same
/// for Q4_K and Q5_K: six bits per value, eight scales then eight minimums.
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
/// The CPU kernel reads the minimum correction off the Q8_K block's `bsums`
/// (sixteen sums of sixteen activations each); the shader folds the same
/// sixteen sums into eight sums of thirty-two activations, which is the same
/// set of products in a different grouping.
fn activation_group_sum(q8k: &BlockQ8K, group: usize) -> i32 {
    let mut sum = 0i32;
    for value in &q8k.qs[group * 32..group * 32 + 32] {
        sum += i32::from(*value);
    }
    sum
}

/// The Q4_K dot the tiled shader computes.
///
/// The CPU kernel keeps one F32 accumulator and, per super-block, subtracts
/// the minimum correction and then adds the main term:
///
/// ```text
/// total -= dmin * min_sum
/// total += d    * main_sum
/// ```
///
/// Both products are separate multiplications and separate additions -- no
/// fused multiply-add, because the CPU kernel does not use one either.
pub(crate) fn q4_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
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

/// The Q5_K dot the tiled shader computes.
///
/// The CPU kernel keeps four F32 accumulators (one per position class inside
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
/// exactly the way the CPU kernel's four lanes do.
pub(crate) fn q5_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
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
                for byte in 0..4 {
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
            // The CPU kernel uses a fused multiply-add here, so the shader
            // has to use one too: a separate multiply and add would round
            // twice and drift.
            sums[class] = (class_sum as f32).mul_add(d, sums[class]);
        }
        correction += dmin * min_sum as f32;
    }
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

/// One u32 of a K-quant weight block.
#[inline]
fn word_at(weight: &[u8], index: usize) -> u32 {
    u32::from_le_bytes([
        weight[index],
        weight[index + 1],
        weight[index + 2],
        weight[index + 3],
    ])
}

/// The twelve packed scale bytes of a K-quant super-block, cut out one byte
/// at a time the way the row and cooperative shaders do it.
///
/// The CPU kernels (and the tiled transcription above) read the same twelve
/// bytes through the `kmask` shuffle; both produce the same eight scales
/// and eight minimums. Transcribing the shader's byte surgery keeps this
/// simulation honest about the bytes its shaders actually read.
fn shader_scale_surgery(h1: u32, h2: u32, h3: u32) -> ([i32; 8], [i32; 8]) {
    let byte = |word: u32, index: u32| (word >> (8 * index)) & 0xff;
    let b4 = byte(h1, 0);
    let b5 = byte(h1, 1);
    let b6 = byte(h1, 2);
    let b7 = byte(h1, 3);
    let b8 = byte(h2, 0);
    let b9 = byte(h2, 1);
    let b10 = byte(h2, 2);
    let b11 = byte(h2, 3);
    let b12 = byte(h3, 0);
    let b13 = byte(h3, 1);
    let b14 = byte(h3, 2);
    let b15 = byte(h3, 3);
    let mut scales = [0i32; 8];
    let mut mins = [0i32; 8];
    scales[0] = (b4 & 63) as i32;
    scales[1] = (b5 & 63) as i32;
    scales[2] = (b6 & 63) as i32;
    scales[3] = (b7 & 63) as i32;
    scales[4] = ((b12 & 15) | ((b4 >> 6) << 4)) as i32;
    scales[5] = ((b13 & 15) | ((b5 >> 6) << 4)) as i32;
    scales[6] = ((b14 & 15) | ((b6 >> 6) << 4)) as i32;
    scales[7] = ((b15 & 15) | ((b7 >> 6) << 4)) as i32;
    mins[0] = (b8 & 63) as i32;
    mins[1] = (b9 & 63) as i32;
    mins[2] = (b10 & 63) as i32;
    mins[3] = (b11 & 63) as i32;
    mins[4] = ((b12 >> 4) | ((b8 >> 6) << 4)) as i32;
    mins[5] = ((b13 >> 4) | ((b9 >> 6) << 4)) as i32;
    mins[6] = ((b14 >> 4) | ((b10 >> 6) << 4)) as i32;
    mins[7] = ((b15 >> 4) | ((b11 >> 6) << 4)) as i32;
    (scales, mins)
}

/// One super-block's contribution in the form both Q4_K shaders end with:
/// the two pre-combined float factors and the two exact integer sums. The
/// row and cooperative kernels get there through different integer
/// groupings -- each is transcribed separately below -- but the float tail
/// that follows is the same code in both shaders, so it is written once.
struct Q4KSuperBlock {
    factor: f32,
    /// The positive minimum scale. The shaders fold the negation into the
    /// term they add, which is the same rounding for every finite input, so
    /// the transcription keeps the CPU kernel's subtraction form -- and a
    /// real weight block carries finite f16 scales.
    minimum_scale: f32,
    main_dot: i32,
    minimum_dot: i32,
}

/// The float tail both Q4_K shaders share: the minimum correction
/// subtracted first and the main term added after, as two separately
/// rounded operations.
///
/// The shaders fold the negation into the factor and add it --
/// `(-q4_min * q8_scale) * minimum_dot` -- which is the same two roundings
/// for every finite input; the sign of a propagated NaN is the only
/// difference, and real weights never contain one.
fn q4_k_accumulate(total: f32, terms: &Q4KSuperBlock) -> f32 {
    let main_term = terms.factor * terms.main_dot as f32;
    let minimum_term = terms.minimum_scale * terms.minimum_dot as f32;
    let total = total - minimum_term;
    total + main_term
}

/// The super-block terms of `q4_k_matmul.comp` (rows >= 2): eight
/// accumulator lanes, one per four-value word of a chunk pair, with the
/// group scale folded into every element's product, and four minimum
/// accumulators each covering two groups with the activations summed per
/// word.
fn q4_k_row_super_block(weight: &[u8], offset: usize, block: &BlockQ8K) -> Q4KSuperBlock {
    let h0 = word_at(weight, offset);
    let q4_scale = crate::ops::f16_to_f32((h0 & 0xffff) as u16);
    let q4_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
    let (scales, mins) = shader_scale_surgery(
        word_at(weight, offset + 4),
        word_at(weight, offset + 8),
        word_at(weight, offset + 12),
    );
    let q8_scale = block.d;
    let mut partial = [0i32; 8];
    let mut minimum_partial = [0i32; 4];
    for pair in 0..4usize {
        let gs_lo = scales[2 * pair];
        let gs_hi = scales[2 * pair + 1];
        let gm_lo = mins[2 * pair];
        let gm_hi = mins[2 * pair + 1];
        for w in 0..8usize {
            // Block word `4 + 8*pair + w`: byte j carries element 4w+j of
            // both groups of the pair -- even group low nibble, odd group
            // high nibble.
            let packed = word_at(weight, offset + 16 + pair * 32 + w * 4);
            let a0 = i32::from(block.qs[64 * pair + 4 * w]);
            let a1 = i32::from(block.qs[64 * pair + 4 * w + 1]);
            let a2 = i32::from(block.qs[64 * pair + 4 * w + 2]);
            let a3 = i32::from(block.qs[64 * pair + 4 * w + 3]);
            let a4 = i32::from(block.qs[64 * pair + 32 + 4 * w]);
            let a5 = i32::from(block.qs[64 * pair + 32 + 4 * w + 1]);
            let a6 = i32::from(block.qs[64 * pair + 32 + 4 * w + 2]);
            let a7 = i32::from(block.qs[64 * pair + 32 + 4 * w + 3]);
            partial[w] += gs_lo * a0 * (packed & 15) as i32;
            partial[w] += gs_lo * a1 * ((packed >> 8) & 15) as i32;
            partial[w] += gs_lo * a2 * ((packed >> 16) & 15) as i32;
            partial[w] += gs_lo * a3 * ((packed >> 24) & 15) as i32;
            partial[w] += gs_hi * a4 * ((packed >> 4) & 15) as i32;
            partial[w] += gs_hi * a5 * ((packed >> 12) & 15) as i32;
            partial[w] += gs_hi * a6 * ((packed >> 20) & 15) as i32;
            partial[w] += gs_hi * a7 * ((packed >> 28) & 15) as i32;
            minimum_partial[pair] += gm_lo * (a0 + a1 + a2 + a3);
            minimum_partial[pair] += gm_hi * (a4 + a5 + a6 + a7);
        }
    }
    Q4KSuperBlock {
        factor: q8_scale * q4_scale,
        minimum_scale: q4_min * q8_scale,
        main_dot: partial.iter().sum(),
        minimum_dot: minimum_partial.iter().sum(),
    }
}

/// The super-block terms of `q4_k_matmul_cooperative.comp` (rows = 1):
/// each of the eight lanes owns the four positions `4L..4L+3` of every
/// group -- its word of each pair -- and sums the four-element dots before
/// the group scale is folded; lanes 0..3 hold the minimum accumulators
/// with the scale folded per element. The eight lane sums are exchanged
/// through shared memory and lane 0 adds them, which is the cross-lane
/// reduction below.
fn q4_k_cooperative_super_block(weight: &[u8], offset: usize, block: &BlockQ8K) -> Q4KSuperBlock {
    let h0 = word_at(weight, offset);
    let q4_scale = crate::ops::f16_to_f32((h0 & 0xffff) as u16);
    let q4_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
    let (scales, mins) = shader_scale_surgery(
        word_at(weight, offset + 4),
        word_at(weight, offset + 8),
        word_at(weight, offset + 12),
    );
    let q8_scale = block.d;
    let mut main_parts = [0i32; 8];
    for lane in 0..8usize {
        // Block word `4 + 8*pair + lane`: byte j carries element
        // `4*lane + j` of both groups of the pair.
        for pair in 0..4usize {
            let packed = word_at(weight, offset + 16 + pair * 32 + lane * 4);
            let gs_lo = scales[2 * pair];
            let gs_hi = scales[2 * pair + 1];
            let a0 = i32::from(block.qs[64 * pair + 4 * lane]);
            let a1 = i32::from(block.qs[64 * pair + 4 * lane + 1]);
            let a2 = i32::from(block.qs[64 * pair + 4 * lane + 2]);
            let a3 = i32::from(block.qs[64 * pair + 4 * lane + 3]);
            let a4 = i32::from(block.qs[64 * pair + 32 + 4 * lane]);
            let a5 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 1]);
            let a6 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 2]);
            let a7 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 3]);
            main_parts[lane] += gs_lo
                * (a0 * (packed & 15) as i32
                    + a1 * ((packed >> 8) & 15) as i32
                    + a2 * ((packed >> 16) & 15) as i32
                    + a3 * ((packed >> 24) & 15) as i32);
            main_parts[lane] += gs_hi
                * (a4 * ((packed >> 4) & 15) as i32
                    + a5 * ((packed >> 12) & 15) as i32
                    + a6 * ((packed >> 20) & 15) as i32
                    + a7 * ((packed >> 28) & 15) as i32);
        }
    }
    let mut minimum_parts = [0i32; 4];
    for lane in 0..4usize {
        for group in 2 * lane..2 * lane + 2 {
            let gm = mins[group];
            for i in 0..32usize {
                minimum_parts[lane] += gm * i32::from(block.qs[group * 32 + i]);
            }
        }
    }
    Q4KSuperBlock {
        factor: q8_scale * q4_scale,
        minimum_scale: q4_min * q8_scale,
        main_dot: main_parts.iter().sum(),
        minimum_dot: minimum_parts.iter().sum(),
    }
}

/// The Q4_K dot the default row shader computes (rows >= 2).
pub(crate) fn q4_k_row_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut block_total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q4K_SIZE;
        if offset + BLOCK_Q4K_SIZE > weight.len() {
            break;
        }
        block_total = q4_k_accumulate(block_total, &q4_k_row_super_block(weight, offset, block));
    }
    block_total
}

/// The Q4_K dot the cooperative shader computes (rows = 1).
pub(crate) fn q4_k_cooperative_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut block_total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q4K_SIZE;
        if offset + BLOCK_Q4K_SIZE > weight.len() {
            break;
        }
        block_total = q4_k_accumulate(
            block_total,
            &q4_k_cooperative_super_block(weight, offset, block),
        );
    }
    block_total
}

/// One super-block's contribution in the form both Q5_K shaders end with:
/// the two pre-combined float factors, the four exact integer class sums,
/// and the exact integer minimum sum.
struct Q5KSuperBlock {
    factor: f32,
    minimum_factor: f32,
    class_totals: [i32; 4],
    minimum_dot: i32,
}

/// The float tail both Q5_K shaders share: the four class accumulators take
/// one fused multiply-add per super-block, the correction is a plain
/// multiplication and a plain addition (it must not be fused), and the
/// classes reduce through the pairwise tree `vaddvq_f32` performs.
fn q5_k_accumulate(sums: &mut [f32; 4], correction: &mut f32, terms: &Q5KSuperBlock) {
    for class in 0..4usize {
        sums[class] = (terms.class_totals[class] as f32).mul_add(terms.factor, sums[class]);
    }
    *correction = *correction + terms.minimum_factor * terms.minimum_dot as f32;
}

/// The Q5_K class pairing: class `i` is word lane `i` plus word lane `i+4`,
/// because lane `w` covers the positions `4w..4w+3` and the class of the
/// position `p` is `(p % 16) / 4`.
fn q5_k_class_totals(partial: &[i32; 8]) -> [i32; 4] {
    [
        partial[0] + partial[4],
        partial[1] + partial[5],
        partial[2] + partial[6],
        partial[3] + partial[7],
    ]
}

/// The super-block terms of `q5_k_matmul.comp` (rows >= 2): the qh word per
/// position word supplies the fifth bits for all eight groups at once
/// (`(qh >> 2p) & 0x01010101`), the 5-bit values are assembled as `ve`/`vo`
/// with the high bit folded into bit 4, and each of the eight word lanes
/// accumulates its own integer with the scale folded after the four-term
/// dot.
fn q5_k_row_super_block(weight: &[u8], offset: usize, block: &BlockQ8K) -> Q5KSuperBlock {
    let h0 = word_at(weight, offset);
    let q5_scale = crate::ops::f16_to_f32((h0 & 0xffff) as u16);
    let q5_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
    let (scales, mins) = shader_scale_surgery(
        word_at(weight, offset + 4),
        word_at(weight, offset + 8),
        word_at(weight, offset + 12),
    );
    let q8_scale = block.d;
    let mut partial = [0i32; 8];
    let mut minimum_partial = [0i32; 4];
    for w in 0..8usize {
        // Block word `4 + w` is the qh word for the positions 4w..4w+3 of
        // every group; block word `12 + 8*pair + w` is the pair's qs word
        // for the same positions.
        let qh_word = word_at(weight, offset + 16 + w * 4);
        for pair in 0..4usize {
            let ql_word = word_at(weight, offset + 48 + pair * 32 + w * 4);
            let gs_lo = scales[2 * pair];
            let gs_hi = scales[2 * pair + 1];
            let gm_lo = mins[2 * pair];
            let gm_hi = mins[2 * pair + 1];
            let hi_lo = (qh_word >> (2 * pair)) & 0x0101_0101;
            let hi_hi = (qh_word >> (2 * pair + 1)) & 0x0101_0101;
            let ve = (ql_word & 0x0f0f_0f0f) | (hi_lo << 4);
            let vo = ((ql_word >> 4) & 0x0f0f_0f0f) | (hi_hi << 4);
            let a0 = i32::from(block.qs[64 * pair + 4 * w]);
            let a1 = i32::from(block.qs[64 * pair + 4 * w + 1]);
            let a2 = i32::from(block.qs[64 * pair + 4 * w + 2]);
            let a3 = i32::from(block.qs[64 * pair + 4 * w + 3]);
            let a4 = i32::from(block.qs[64 * pair + 32 + 4 * w]);
            let a5 = i32::from(block.qs[64 * pair + 32 + 4 * w + 1]);
            let a6 = i32::from(block.qs[64 * pair + 32 + 4 * w + 2]);
            let a7 = i32::from(block.qs[64 * pair + 32 + 4 * w + 3]);
            partial[w] += gs_lo
                * (a0 * (ve & 0xff) as i32
                    + a1 * ((ve >> 8) & 0xff) as i32
                    + a2 * ((ve >> 16) & 0xff) as i32
                    + a3 * ((ve >> 24) & 0xff) as i32);
            partial[w] += gs_hi
                * (a4 * (vo & 0xff) as i32
                    + a5 * ((vo >> 8) & 0xff) as i32
                    + a6 * ((vo >> 16) & 0xff) as i32
                    + a7 * ((vo >> 24) & 0xff) as i32);
            minimum_partial[pair] += gm_lo * (a0 + a1 + a2 + a3);
            minimum_partial[pair] += gm_hi * (a4 + a5 + a6 + a7);
        }
    }
    Q5KSuperBlock {
        factor: q8_scale * q5_scale,
        minimum_factor: -q5_min * q8_scale,
        class_totals: q5_k_class_totals(&partial),
        minimum_dot: minimum_partial.iter().sum(),
    }
}

/// The super-block terms of `q5_k_matmul_cooperative.comp` (rows = 1):
/// lane `L` reads one qh word -- the one covering the positions
/// `4L..4L+3` of every group -- and one qs word per pair, so each lane's
/// integer is exactly the row kernel's word lane `L`; lanes 0..3 hold the
/// minimum accumulators with the scale folded per element.
fn q5_k_cooperative_super_block(weight: &[u8], offset: usize, block: &BlockQ8K) -> Q5KSuperBlock {
    let h0 = word_at(weight, offset);
    let q5_scale = crate::ops::f16_to_f32((h0 & 0xffff) as u16);
    let q5_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
    let (scales, mins) = shader_scale_surgery(
        word_at(weight, offset + 4),
        word_at(weight, offset + 8),
        word_at(weight, offset + 12),
    );
    let q8_scale = block.d;
    let mut main_parts = [0i32; 8];
    for lane in 0..8usize {
        // Block word `4 + lane` is the qh word for the positions
        // 4*lane..4*lane+3 of every group; block word `12 + 8*pair + lane`
        // is the pair's qs word for the same positions.
        let qh_word = word_at(weight, offset + 16 + lane * 4);
        for pair in 0..4usize {
            let ql_word = word_at(weight, offset + 48 + pair * 32 + lane * 4);
            let gs_lo = scales[2 * pair];
            let gs_hi = scales[2 * pair + 1];
            let hi_lo = (qh_word >> (2 * pair)) & 0x0101_0101;
            let hi_hi = (qh_word >> (2 * pair + 1)) & 0x0101_0101;
            let ve = (ql_word & 0x0f0f_0f0f) | (hi_lo << 4);
            let vo = ((ql_word >> 4) & 0x0f0f_0f0f) | (hi_hi << 4);
            let a0 = i32::from(block.qs[64 * pair + 4 * lane]);
            let a1 = i32::from(block.qs[64 * pair + 4 * lane + 1]);
            let a2 = i32::from(block.qs[64 * pair + 4 * lane + 2]);
            let a3 = i32::from(block.qs[64 * pair + 4 * lane + 3]);
            let a4 = i32::from(block.qs[64 * pair + 32 + 4 * lane]);
            let a5 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 1]);
            let a6 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 2]);
            let a7 = i32::from(block.qs[64 * pair + 32 + 4 * lane + 3]);
            main_parts[lane] += gs_lo
                * (a0 * (ve & 0xff) as i32
                    + a1 * ((ve >> 8) & 0xff) as i32
                    + a2 * ((ve >> 16) & 0xff) as i32
                    + a3 * ((ve >> 24) & 0xff) as i32);
            main_parts[lane] += gs_hi
                * (a4 * (vo & 0xff) as i32
                    + a5 * ((vo >> 8) & 0xff) as i32
                    + a6 * ((vo >> 16) & 0xff) as i32
                    + a7 * ((vo >> 24) & 0xff) as i32);
        }
    }
    let mut minimum_parts = [0i32; 4];
    for lane in 0..4usize {
        for group in 2 * lane..2 * lane + 2 {
            let gm = mins[group];
            for i in 0..32usize {
                minimum_parts[lane] += gm * i32::from(block.qs[group * 32 + i]);
            }
        }
    }
    Q5KSuperBlock {
        factor: q8_scale * q5_scale,
        minimum_factor: -q5_min * q8_scale,
        class_totals: q5_k_class_totals(&main_parts),
        minimum_dot: minimum_parts.iter().sum(),
    }
}

/// The Q5_K dot the default row shader computes (rows >= 2).
pub(crate) fn q5_k_row_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q5K_SIZE;
        if offset + BLOCK_Q5K_SIZE > weight.len() {
            break;
        }
        q5_k_accumulate(
            &mut sums,
            &mut correction,
            &q5_k_row_super_block(weight, offset, block),
        );
    }
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

/// The Q5_K dot the cooperative shader computes (rows = 1).
pub(crate) fn q5_k_cooperative_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q5K_SIZE;
        if offset + BLOCK_Q5K_SIZE > weight.len() {
            break;
        }
        q5_k_accumulate(
            &mut sums,
            &mut correction,
            &q5_k_cooperative_super_block(weight, offset, block),
        );
    }
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

#[cfg(test)]
mod tests {
    use super::{
        q4_k_cooperative_shader_dot, q4_k_row_shader_dot, q4_k_row_super_block, q4_k_shader_dot,
        q5_k_cooperative_shader_dot, q5_k_row_shader_dot, q5_k_row_super_block, q5_k_shader_dot,
        Q4KSuperBlock, Q5KSuperBlock,
    };
    use crate::ops::quant::{quantize_row_q8_k, BlockQ8K};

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

    /// The Q4_K shader arithmetic has to agree with the shared order bit for
    /// bit.
    ///
    /// The comparison is against the reference, not against a CPU kernel, so
    /// the test runs on every architecture: the reference *is* the order, and
    /// the CPU kernels are checked against it separately.
    #[test]
    fn q4_k_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q4k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let actual = q4_k_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q4_K shader arithmetic differs from the shared order (seed {seed}): \
                 shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for Q5_K.
    #[test]
    fn q5_k_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q5k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let actual = q5_k_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q5_K shader arithmetic differs from the shared order (seed {seed}): \
                 shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for the default row kernel (rows >= 2): the projection every
    /// multi-row dispatch takes.
    #[test]
    fn q4_k_row_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q4k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let actual = q4_k_row_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q4_K row shader arithmetic differs from the shared order (seed {seed}): \
                 shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for the cooperative kernel (rows = 1, the resident-decode
    /// path `record_linear_dispatch` swaps in).
    #[test]
    fn q4_k_cooperative_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q4k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let actual = q4_k_cooperative_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q4_K cooperative shader arithmetic differs from the shared order \
                 (seed {seed}): shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for the Q5_K row kernel (rows >= 2).
    #[test]
    fn q5_k_row_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q5k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let actual = q5_k_row_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q5_K row shader arithmetic differs from the shared order (seed {seed}): \
                 shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The same for the Q5_K cooperative kernel (rows = 1).
    #[test]
    fn q5_k_cooperative_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q5k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let actual = q5_k_cooperative_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q5_K cooperative shader arithmetic differs from the shared order \
                 (seed {seed}): shader={actual:e} reference={expected:e}"
            );
        }
    }

    /// The order the simulations constrain is only constrained if breaking
    /// it changes the bits. Each mutation below shuffles exactly one term
    /// of the accumulation order the shaders' own comments call load
    /// bearing; every one of them has to diverge from the shared order on
    /// at least one seed, otherwise the equality tests above pass vacuously
    /// and a shader drifting from its transcription would go unnoticed.
    ///
    /// The fold under test is shared by the row and cooperative shaders, so
    /// exercising it through the row terms covers both.
    #[test]
    fn the_simulations_are_sensitive_to_a_shuffled_order() {
        use crate::ops::quant::kquant_i32_first::{
            vec_dot_q4k_q8k_i32_first, vec_dot_q5k_q8k_i32_first,
        };

        // Q4_K: the minimum correction has to land before the main term, as
        // two separately rounded operations.
        let (mut main_first_hits, mut fused_terms_hits) = (0usize, 0usize);
        for seed in 1..16u64 {
            let weights = pseudo_random_bytes(seed, 144 * 4);
            let input = activations(seed, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let reference = vec_dot_q4k_q8k_i32_first(&weights, &q8k);
            let (mut canonical, mut main_first, mut fused) = (0.0f32, 0.0f32, 0.0f32);
            for (index, block) in q8k.iter().enumerate() {
                let offset = index * 144;
                if offset + 144 > weights.len() {
                    break;
                }
                let terms = q4_k_row_super_block(&weights, offset, block);
                let main_term = terms.factor * terms.main_dot as f32;
                let minimum_term = terms.minimum_scale * terms.minimum_dot as f32;
                canonical = (canonical - minimum_term) + main_term;
                main_first = (main_first + main_term) - minimum_term;
                fused = fused + (main_term - minimum_term);
            }
            assert_eq!(
                canonical.to_bits(),
                reference.to_bits(),
                "seed {seed}: the canonical fold left the shared order"
            );
            if main_first.to_bits() != reference.to_bits() {
                main_first_hits += 1;
            }
            if fused.to_bits() != reference.to_bits() {
                fused_terms_hits += 1;
            }
        }
        assert!(
            main_first_hits >= 1,
            "adding the main term before the minimum correction never changed a bit; \
             the Q4_K equality tests have no teeth"
        );
        assert!(
            fused_terms_hits >= 1,
            "fusing the two terms of a super-block never changed a bit; \
             the Q4_K equality tests have no teeth"
        );

        // Q5_K: the class sums have to be fused multiply-adds, the four
        // classes have to reduce through the pairwise tree, and the
        // correction has to stay an unfused multiply and add.
        let (mut linear_tree_hits, mut unfused_class_hits) = (0usize, 0usize);
        for seed in 1..16u64 {
            let weights = pseudo_random_bytes(seed + 100, 176 * 4);
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let reference = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let mut sums = [0.0f32; 4];
            let mut correction = 0.0f32;
            let mut unfused_sums = [0.0f32; 4];
            let mut unfused_correction = 0.0f32;
            for (index, block) in q8k.iter().enumerate() {
                let offset = index * 176;
                if offset + 176 > weights.len() {
                    break;
                }
                let terms = q5_k_row_super_block(&weights, offset, block);
                for class in 0..4usize {
                    sums[class] =
                        (terms.class_totals[class] as f32).mul_add(terms.factor, sums[class]);
                    unfused_sums[class] =
                        unfused_sums[class] + (terms.class_totals[class] as f32) * terms.factor;
                }
                correction = correction + terms.minimum_factor * terms.minimum_dot as f32;
            }
            let canonical = correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]));
            assert_eq!(
                canonical.to_bits(),
                reference.to_bits(),
                "seed {seed}: the canonical fold left the shared order"
            );
            let linear_tree = correction + (((sums[0] + sums[1]) + sums[2]) + sums[3]);
            if linear_tree.to_bits() != reference.to_bits() {
                linear_tree_hits += 1;
            }
            let unfused = unfused_correction
                + ((unfused_sums[0] + unfused_sums[1]) + (unfused_sums[2] + unfused_sums[3]));
            if unfused.to_bits() != reference.to_bits() {
                unfused_class_hits += 1;
            }
        }
        assert!(
            linear_tree_hits >= 1,
            "reducing the four classes linearly never changed a bit; \
             the Q5_K equality tests have no teeth"
        );
        assert!(
            unfused_class_hits >= 1,
            "unfusing the class multiply-adds never changed a bit; \
             the Q5_K equality tests have no teeth"
        );

        // Fusing the correction is only observable through the final dot
        // when the correction dominates the class sums -- otherwise the
        // last addition absorbs the one-ulp difference, and random headers
        // almost never land there. So this mutation runs on a header-pinned
        // dataset: a subnormal d and a near-maximal dmin in every block,
        // which is the regime where the constraint bites.
        let mut fused_correction_hits = 0usize;
        for seed in 1..16u64 {
            let mut weights = pseudo_random_bytes(seed + 100, 176 * 4);
            for block in 0..4usize {
                // d = 2 * 2^-24 (subnormal), dmin = 57344.
                weights[block * 176..block * 176 + 4].copy_from_slice(&[0x02, 0x00, 0x00, 0x7b]);
            }
            let input = activations(seed + 100, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let reference = vec_dot_q5k_q8k_i32_first(&weights, &q8k);
            let mut sums = [0.0f32; 4];
            let mut correction = 0.0f32;
            let mut fused_correction = 0.0f32;
            for (index, block) in q8k.iter().enumerate() {
                let offset = index * 176;
                if offset + 176 > weights.len() {
                    break;
                }
                let terms = q5_k_row_super_block(&weights, offset, block);
                for class in 0..4usize {
                    sums[class] =
                        (terms.class_totals[class] as f32).mul_add(terms.factor, sums[class]);
                }
                correction = correction + terms.minimum_factor * terms.minimum_dot as f32;
                fused_correction = terms
                    .minimum_factor
                    .mul_add(terms.minimum_dot as f32, fused_correction);
            }
            let canonical = correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]));
            assert_eq!(
                canonical.to_bits(),
                reference.to_bits(),
                "seed {seed}: the canonical fold left the shared order on pinned headers"
            );
            let fused = fused_correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]));
            if fused.to_bits() != reference.to_bits() {
                fused_correction_hits += 1;
            }
        }
        assert!(
            fused_correction_hits >= 1,
            "fusing the correction never changed a bit; \
             the Q5_K equality tests have no teeth"
        );
    }
}
