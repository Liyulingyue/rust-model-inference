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
//! So the arithmetic is written out here in Rust, exactly as each shader
//! performs it, and compared against the shared-order reference
//! (`crate::ops::quant::kquant_i32_first`). That reference is the executable
//! definition of the order: every architecture's CPU kernel implements it, so
//! a shader that matches the reference matches the CPU everywhere.
//!
//! # The shaders
//!
//! Five formats, three paths:
//!
//! * **row** -- `q4_k_matmul.comp`, `q5_k_matmul.comp`, `q2_k_matmul.comp`,
//!   `q3_k_matmul.comp`, `q6_k_matmul.comp`. The default path for two or
//!   more rows; one invocation computes a whole output row.
//! * **cooperative** -- `q4_k_matmul_cooperative.comp`,
//!   `q5_k_matmul_cooperative.comp`. Eight lanes share one output row; this is
//!   the path a one-row dispatch takes.
//! * **tiled DP4A** -- `q4_k_matmul_tiled_dp4a.comp`,
//!   `q5_k_matmul_tiled_dp4a.comp`. Behind `RMI_GPU_KQUANT_TILED=1`.
//!
//! The paired kernels in `k_pairs.glsl` compute two output rows at once --
//! two activation bytes share one integer dot product -- and keep their two
//! lanes in a `vec2`. Their F32 order is the per-slot kernel's: the factor
//! is rounded, the product with the integer sum is rounded, and only then is
//! it added to the total. They used to fold the last two steps into a fused
//! multiply-add, which made them the one path that was **not** the CPU's
//! (COMPLETED_NOTES §1.14); the device test
//! (`vulkan::ops::tests::paired_k_quant_experts_match_the_per_slot_kernel_bit_for_bit`)
//! now says they are.
//!
//! Q4_K keeps one F32 accumulator per row and, per super-block, adds the
//! minimum correction and then the main term, each a separately rounded
//! multiplication and addition. Q5_K keeps four F32 accumulators per row --
//! one per position class inside a 32-value group, fed by a fused
//! multiply-add -- plus a separate correction accumulator.
//!
//! Q2_K and Q3_K shaders keep one F32 accumulator per row and transcribe
//! their **scalar** kernels' order: the integer `aux32`/`sumi` sums are exact, and
//! the float epilogue is the scalar's -- eight unfused
//! `total += d * float(aux)` terms, plus the minimum correction for Q2_K.
//! Q2_K has no NEON variant, so every host runs either the scalar itself or
//! an AVX2 kernel that reproduces it bit for bit. Q3_K's default aarch64 NEON
//! kernel also reproduces the scalar order bit for bit; setting
//! `RMI_Q3K_NEON_DOTPROD=1` opts into a dotprod path
//! (`vec_dot_q3k_q8k_neon_dotprod`) that follows llama.cpp's 16-element span
//! grouping and differs from this scalar order by at most one ULP in the
//! float epilogue. The shader stays on the scalar order, so the parity test
//! compares it against `vec_dot_q3k_q8k_scalar` rather than the aarch64
//! dispatcher. Q6_K transcribes the i32-first reference
//! (`vec_dot_q6k_q8k_i32_first`, the dotprod NEON kernel's order): four F32
//! lanes per row, one fused multiply-add each per super-block, reduced with
//! the `vaddvq_f32` pairwise tree.
//!
//! The paths of a format share one order of F32 operations; what
//! differs is how the integer sums are spread over invocations, and an
//! integer sum is exact however it is spread. So the cooperative shaders'
//! arithmetic is the row shaders': they exchange the same lane sums through
//! shared memory and then perform the same F32 statements. The tiled shaders
//! phrase the same arithmetic with DP4A and per-token accumulators, and are
//! transcribed in that shape.
//!
//! # The tie to the shader source
//!
//! A transcription is a copy, and a copy does not change when the shader
//! does. On its own it documents the order and proves that *this* order is the
//! shared one; it cannot notice an edit to the shader. So the test module
//! ties every transcription to its shader's text: `float_statements` lists,
//! in order, the lines of a shader that touch an F32 value, and the test
//! asserts that the list is exactly the one the transcription was derived
//! from. An edit to any of them -- a term moved, a multiply fused, a
//! conversion taken before the integer sum -- fails the test, and whoever
//! made it has to re-derive the transcription here, where the comparison
//! with the reference says whether the new order is still the shared one.
//!
//! The tie reads the text, not the compiled shader, and only its F32-level
//! lines: a wrong nibble or a wrong scale in the integer part is invisible to
//! it. That is for a device test, and `matmul_iq::gpu_cpu_parity` has two:
//! `iq_and_k_quant_gpu_matches_cpu_bitwise_on_real_weights` runs the shaders
//! on a real model's weights, where there are a hardware device and the
//! model files, and `k_quant_gpu_matches_cpu_bitwise_on_synthetic_weights`
//! runs the five K-quants on weights from this module's `vectors`, on any
//! device -- CI runs it on Lavapipe.
//!
//! This module itself needs no device: it is pure arithmetic, compiled only
//! for the tests, with the `vulkan` feature -- which is how the CI runner
//! without a GPU runs it.

use crate::ops::quant::{
    BlockQ8K, BLOCK_Q2K_SIZE, BLOCK_Q3K_SIZE, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE,
};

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

/// A little-endian `u32` at `byte` of a weight block: the shaders'
/// `weight_word`.
fn word_at(block: &[u8], byte: usize) -> u32 {
    u32::from_le_bytes([
        block[byte],
        block[byte + 1],
        block[byte + 2],
        block[byte + 3],
    ])
}

/// The sum of four activations.
fn sum4(activations: &[i8]) -> i32 {
    activations.iter().map(|&value| i32::from(value)).sum()
}

/// The 12 scale bytes at the start of a block, as the unpacker takes them.
fn scales_and_mins(block: &[u8]) -> ([u8; 8], [u8; 8]) {
    let packed: &[u8; 12] = block[4..16]
        .try_into()
        .expect("a K-quant block carries twelve scale bytes");
    unpack_scales_mins(packed)
}

/// `partial` and `minimum_partial`, the integer sums the Q4_K row and
/// cooperative shaders form per super-block.
///
/// Lane `w` owns the four positions `4w..4w+3` of every 32-value group, and
/// one word of a chunk carries the nibbles of both groups of a pair for
/// exactly those positions: the low nibble of byte `j` is the even group's
/// value at position `4w+j`, its high nibble the odd group's. A lane's partial
/// is therefore the scaled dot of its four positions over the eight groups.
/// The four minimum partials cover one group pair each.
///
/// The row shader has one invocation fill all eight entries. The cooperative
/// shader has eight lanes fill one each -- and lanes `0..4` the minimum
/// partials -- and exchanges them through shared memory; lane 0 cannot
/// multiply by the block scale until the barrier has let all of them through.
/// The integers are the same either way.
fn q4_k_lane_partials(block: &[u8], activations: &[i8; 256]) -> ([i32; 8], [i32; 4]) {
    let (scales, mins) = scales_and_mins(block);
    let mut partial = [0i32; 8];
    let mut minimum_partial = [0i32; 4];
    for pair in 0..4usize {
        for lane in 0..8usize {
            let word = word_at(block, 16 + 32 * pair + 4 * lane);
            let low = &activations[64 * pair + 4 * lane..64 * pair + 4 * lane + 4];
            let high = &activations[64 * pair + 32 + 4 * lane..64 * pair + 32 + 4 * lane + 4];
            for j in 0..4 {
                partial[lane] += i32::from(scales[2 * pair])
                    * i32::from(low[j])
                    * ((word >> (8 * j)) & 0xf) as i32;
                partial[lane] += i32::from(scales[2 * pair + 1])
                    * i32::from(high[j])
                    * ((word >> (8 * j + 4)) & 0xf) as i32;
            }
            minimum_partial[pair] +=
                i32::from(mins[2 * pair]) * sum4(low) + i32::from(mins[2 * pair + 1]) * sum4(high);
        }
    }
    (partial, minimum_partial)
}

/// The same for Q5_K, where every value has a fifth bit.
///
/// The block's `qh` bytes hold one high bit per value, one bit per group, so
/// byte `j` of `qh` word `w` carries the high bits of positions `4w+j` for
/// all eight groups. A pair reads bits `2p` and `2p+1`; the bit is folded
/// into bit 4 of the nibble before the multiply.
fn q5_k_lane_partials(block: &[u8], activations: &[i8; 256]) -> ([i32; 8], [i32; 4]) {
    let (scales, mins) = scales_and_mins(block);
    let mut partial = [0i32; 8];
    let mut minimum_partial = [0i32; 4];
    for lane in 0..8usize {
        let qh_word = word_at(block, 16 + 4 * lane);
        for pair in 0..4usize {
            let qs_word = word_at(block, 48 + 32 * pair + 4 * lane);
            let low = &activations[64 * pair + 4 * lane..64 * pair + 4 * lane + 4];
            let high = &activations[64 * pair + 32 + 4 * lane..64 * pair + 32 + 4 * lane + 4];
            let low_fifth = (qh_word >> (2 * pair)) & 0x0101_0101;
            let high_fifth = (qh_word >> (2 * pair + 1)) & 0x0101_0101;
            for j in 0..4 {
                let even = ((qs_word >> (8 * j)) & 0xf) | (((low_fifth >> (8 * j)) & 1) << 4);
                let odd = ((qs_word >> (8 * j + 4)) & 0xf) | (((high_fifth >> (8 * j)) & 1) << 4);
                partial[lane] += i32::from(scales[2 * pair]) * i32::from(low[j]) * even as i32;
                partial[lane] += i32::from(scales[2 * pair + 1]) * i32::from(high[j]) * odd as i32;
            }
            minimum_partial[pair] +=
                i32::from(mins[2 * pair]) * sum4(low) + i32::from(mins[2 * pair + 1]) * sum4(high);
        }
    }
    (partial, minimum_partial)
}

/// The Q4_K dot the tiled DP4A shader computes.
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
pub(crate) fn q4_k_tiled_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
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

/// The Q5_K dot the tiled DP4A shader computes.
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
pub(crate) fn q5_k_tiled_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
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

/// The Q4_K dot the row shader (`q4_k_matmul.comp`) computes.
///
/// One F32 accumulator per row. Per super-block, once the eight lane partials
/// and the four minimum partials are summed in integers:
///
/// ```text
/// factor        = q8_scale * q4_scale
/// main_term     = factor * float(main_dot)
/// minimum_term  = (-q4_min * q8_scale) * float(minimum_dot)
/// block_total   = block_total + minimum_term
/// block_total   = block_total + main_term
/// ```
///
/// The minimum term goes in first, as its own rounded operation, and it is
/// negative where the CPU kernel subtracts a positive correction. Nothing is
/// fused, because the CPU kernel fuses nothing for Q4_K.
///
/// The accumulations are spelled out as the shader spells them, not as
/// `+=`, so that each line can be checked against the pinned statement.
#[allow(clippy::assign_op_pattern)]
pub(crate) fn q4_k_row_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    q4_k_row_shader_dot_impl::<false>(weight, q8k)
}

fn q4_k_row_shader_dot_impl<const BLOCK: bool>(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut block_total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q4K_SIZE;
        if offset + BLOCK_Q4K_SIZE > weight.len() {
            break;
        }
        let bytes = &weight[offset..offset + BLOCK_Q4K_SIZE];
        let h0 = word_at(bytes, 0);
        let q4_scale = crate::ops::f16_to_f32(h0 as u16);
        let q4_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
        let q8_scale = block.d;
        let (partial, minimum_partial) = q4_k_lane_partials(bytes, &block.qs);

        let factor = q8_scale * q4_scale;
        let main_dot: i32 = partial.iter().sum();
        let minimum_dot: i32 = minimum_partial.iter().sum();
        let main_term = factor * main_dot as f32;
        let minimum_term = (-q4_min * q8_scale) * minimum_dot as f32;
        if BLOCK {
            block_total = (-q4_min * q8_scale).mul_add(minimum_dot as f32, block_total);
            block_total = factor.mul_add(main_dot as f32, block_total);
        } else {
            block_total = block_total + minimum_term;
            block_total = block_total + main_term;
        }
    }
    block_total
}

/// The Q4_K dot the cooperative shader (`q4_k_matmul_cooperative.comp`)
/// computes.
///
/// Eight lanes share one output row. Each lane computes one entry of
/// `partial` in its own registers, lanes `0..4` also compute the minimum
/// partials, and every lane writes its integers to shared memory. Only after
/// the barrier does lane 0 sum all eight main parts and all four minimum
/// parts -- no lane may touch the block scale before the whole integer sum
/// is in -- and what lane 0 does then is the row shader's five statements, on
/// the same integers. So this is [`q4_k_row_shader_dot`].
pub(crate) fn q4_k_cooperative_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    q4_k_row_shader_dot(weight, q8k)
}

/// The Q5_K dot the row shader (`q5_k_matmul.comp`) computes.
///
/// Four F32 accumulators per row, one per position class inside a 32-value
/// group, plus a correction accumulator. Per super-block:
///
/// ```text
/// factor          = q8_scale * q5_scale
/// sums[c]         = fma(float(partial[c] + partial[c + 4]), factor, sums[c])
/// minimum_factor  = -q5_min * q8_scale
/// minimum_term    = minimum_factor * float(minimum_dot)
/// correction      = correction + minimum_term
/// ```
///
/// and at the end `correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))`.
/// Lane `c` and lane `c + 4` hold positions `4c..4c+3` and `4c + 16..4c + 19`
/// of every group, which is the CPU kernel's position class `c`. The main
/// term is fused because the CPU kernel fuses it; the correction is not,
/// because the CPU kernel does not fuse that one.
///
/// Spelled as the shader spells it -- no `+=` -- so that each line can be
/// checked against the pinned statement.
#[allow(clippy::assign_op_pattern)]
pub(crate) fn q5_k_row_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    q5_k_row_shader_dot_impl::<false>(weight, q8k)
}

fn q5_k_row_shader_dot_impl<const BLOCK: bool>(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q5K_SIZE;
        if offset + BLOCK_Q5K_SIZE > weight.len() {
            break;
        }
        let bytes = &weight[offset..offset + BLOCK_Q5K_SIZE];
        let h0 = word_at(bytes, 0);
        let q5_scale = crate::ops::f16_to_f32(h0 as u16);
        let q5_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
        let q8_scale = block.d;
        let (partial, minimum_partial) = q5_k_lane_partials(bytes, &block.qs);

        let factor = q8_scale * q5_scale;
        let mut main_dot = 0;
        for position_class in 0..4usize {
            let class_sum = partial[position_class] + partial[position_class + 4];
            if BLOCK {
                main_dot += class_sum;
            } else {
                sums[position_class] = (class_sum as f32).mul_add(factor, sums[position_class]);
            }
        }
        let minimum_dot: i32 = minimum_partial.iter().sum();
        let minimum_factor = -q5_min * q8_scale;
        let minimum_term = minimum_factor * minimum_dot as f32;
        correction += if BLOCK {
            factor.mul_add(main_dot as f32, minimum_term)
        } else {
            minimum_term
        };
    }
    let s01 = sums[0] + sums[1];
    let s23 = sums[2] + sums[3];
    correction + (s01 + s23)
}

/// The Q5_K dot the cooperative shader (`q5_k_matmul_cooperative.comp`)
/// computes.
///
/// Lanes `0..4` each keep one class accumulator and lane 0 the correction
/// accumulator; per super-block each lane forms its class sum from two
/// exchanged lane partials and applies the row shader's fused multiply-add,
/// and lane 0 applies the correction. After the last super-block the four
/// class accumulators and the correction go through shared memory, and lane 0
/// reduces them with the same pairwise tree. Same statements on the same
/// integers as [`q5_k_row_shader_dot`].
pub(crate) fn q5_k_cooperative_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    q5_k_row_shader_dot(weight, q8k)
}

/// The Q2_K dot the row shader (`q2_k_matmul.comp`) computes.
///
/// The canonical Q2_K order is the scalar kernel's
/// (`crate::ops::quant::vec_dot_q2k_q8k_scalar`), and the shader transcribes
/// it: `aux32[l]` (l = 4j+s) and `sumi` are exact integers, and the float
/// epilogue is the scalar's -- eight unfused `total += d * float(aux32[l])`
/// terms, then the minimum correction `dmin * q8_scale * float(sumi)`
/// subtracted with `dmin` kept raw and positive.
pub(crate) fn q2_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q2K_SIZE;
        if offset + BLOCK_Q2K_SIZE > weight.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([
            weight[offset + 80],
            weight[offset + 81],
        ])) * block.d;
        let dmin = crate::ops::f16_to_f32(u16::from_le_bytes([
            weight[offset + 82],
            weight[offset + 83],
        ]));

        // Scales bytes [0..16]: low nibble = sub-block scale, high nibble =
        // sub-block minimum.
        let mut sc = [0i32; 16];
        let mut mn = [0i32; 16];
        for i in 0..16usize {
            let b = weight[offset + i];
            sc[i] = i32::from(b & 0xf);
            mn[i] = i32::from((b >> 4) & 0xf);
        }

        // sumi = Σ mn[s]*bsums[s]. The shader re-derives the sixteen sums of
        // sixteen activations from the staged q8 bytes; the integers are the
        // block's bsums.
        let mut sumi = 0i32;
        for group in 0..16usize {
            let mut sum = 0i32;
            for r in 0..16usize {
                sum += i32::from(block.qs[16 * group + r]);
            }
            sumi += mn[group] * sum;
        }

        // aux32[l] = sc[2l]*dotA + sc[2l+1]*dotB over the sub-block pair's
        // two 16-element halves; plane (j, s) covers the elements
        // 128j+32s..128j+32s+32.
        let mut aux32 = [0i32; 8];
        for j in 0..2usize {
            for s in 0..4usize {
                let mut dot_a = 0i32;
                let mut dot_b = 0i32;
                for t in 0..16usize {
                    let va = ((weight[offset + 16 + 32 * j + t] >> (2 * s)) & 0x3) as i32;
                    let vb = ((weight[offset + 16 + 32 * j + 16 + t] >> (2 * s)) & 0x3) as i32;
                    dot_a += va * i32::from(block.qs[128 * j + 32 * s + t]);
                    dot_b += vb * i32::from(block.qs[128 * j + 32 * s + 16 + t]);
                }
                aux32[4 * j + s] = sc[8 * j + 2 * s] * dot_a + sc[8 * j + 2 * s + 1] * dot_b;
            }
        }

        for l in 0..8usize {
            total += d * aux32[l] as f32;
        }
        total -= dmin * block.d * sumi as f32;
    }
    total
}

/// The Q3_K dot the row shader (`q3_k_matmul.comp`) computes.
///
/// The canonical Q3_K order is the scalar kernel's
/// (`crate::ops::quant::vec_dot_q3k_q8k_scalar`): `aux32[l]` collects the
/// products of the elements congruent to `l` modulo eight (integers, exact),
/// and the float epilogue is the eight sequential unfused
/// `total += d * float(aux32[l])` terms. Q3_K has no minimum term.
pub(crate) fn q3_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut total = 0.0f32;
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q3K_SIZE;
        if offset + BLOCK_Q3K_SIZE > weight.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([
            weight[offset + 108],
            weight[offset + 109],
        ])) * block.d;

        // Six-bit scales from aux0/aux1/aux2 (u32 at boff+96/100/104),
        // minus 32. The per-entry surgery below is the shader's byte-granular
        // form of the scalar kernel's `kmask` deinterleave.
        let aux0 = u32::from_le_bytes([
            weight[offset + 96],
            weight[offset + 97],
            weight[offset + 98],
            weight[offset + 99],
        ]);
        let aux1 = u32::from_le_bytes([
            weight[offset + 100],
            weight[offset + 101],
            weight[offset + 102],
            weight[offset + 103],
        ]);
        let aux2 = u32::from_le_bytes([
            weight[offset + 104],
            weight[offset + 105],
            weight[offset + 106],
            weight[offset + 107],
        ]);
        let mut sc = [0i32; 16];
        for k in 0..4usize {
            sc[k] = (((aux0 >> (8 * k)) & 0x0f) | (((aux2 >> (8 * k)) & 0x03) << 4)) as i32 - 32;
            sc[4 + k] =
                (((aux1 >> (8 * k)) & 0x0f) | (((aux2 >> (8 * k + 2)) & 0x03) << 4)) as i32 - 32;
            sc[8 + k] = (((aux0 >> (8 * k + 4)) & 0x0f) | (((aux2 >> (8 * k + 4)) & 0x03) << 4))
                as i32
                - 32;
            sc[12 + k] = (((aux1 >> (8 * k + 4)) & 0x0f) | (((aux2 >> (8 * k + 6)) & 0x03) << 4))
                as i32
                - 32;
        }

        let hm = &weight[offset..offset + 32];
        let qs_b = &weight[offset + 32..offset + 96];

        // aux32[l] = Σ_{e ≡ l (mod 8)} scale(e/16)*q3(e)*act(e) with
        // q3 = ((qs >> 2s) & 3) - 4*(hmask bit clear).
        let mut aux32 = [0i32; 8];
        for j in 0..2usize {
            for s in 0..4usize {
                for t in 0..32usize {
                    let v = ((qs_b[32 * j + t] >> (2 * s)) & 0x3) as i32;
                    let bit_set = (hm[t] >> (4 * j + s)) & 1 == 1;
                    let q3 = v - if bit_set { 0 } else { 4 };
                    let e = 128 * j + 32 * s + t;
                    aux32[e & 7] += sc[8 * j + 2 * s + (t >> 4)] * q3 * i32::from(block.qs[e]);
                }
            }
        }

        for l in 0..8usize {
            total += d * aux32[l] as f32;
        }
    }
    total
}

/// The Q6_K dot the row shader (`q6_k_matmul.comp`) computes.
///
/// The canonical Q6_K order is the i32-first reference
/// (`crate::ops::quant::kquant_i32_first::vec_dot_q6k_q8k_i32_first`, the
/// dotprod NEON kernel's): four integer lanes per row, lane `l` owning the
/// positions `4l..4l+3` of every 16-element span, with each span's dot
/// folded in exact as `scales[8c+2g+h] * Σ_j (code-32)*act`. One fused
/// multiply-add joins each lane's running F32 sum per super-block, and the
/// row result is the `vaddvq_f32` pairwise tree.
pub(crate) fn q6_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    q6_k_shader_dot_impl::<false>(weight, q8k)
}

fn q6_k_shader_dot_impl<const BLOCK: bool>(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mut sums = [0.0f32; 4];
    for (index, block) in q8k.iter().enumerate() {
        let offset = index * BLOCK_Q6K_SIZE;
        if offset + BLOCK_Q6K_SIZE > weight.len() {
            break;
        }
        let d = crate::ops::f16_to_f32(u16::from_le_bytes([
            weight[offset + 208],
            weight[offset + 209],
        ])) * block.d;
        let scales = &weight[offset + 192..offset + 208];

        let mut lanes = [0i32; 4];
        // (c, nib, p) fixes the quarter g = 2*nib + p: p = g&1 selects the
        // ql byte pair (odd quarters read +32 bytes), nib = g>>1 selects the
        // nibble plane, and the span (g, h) covers the elements
        // 128c+32g+16h..+16 with the scale scales[8c+2g+h].
        for c in 0..2usize {
            for nib in 0..2usize {
                for p in 0..2usize {
                    let g = 2 * nib + p;
                    for h in 0..2usize {
                        let scale = i32::from(scales[8 * c + 2 * g + h] as i8);
                        let mut span_dot = [0i32; 4];
                        for lane in 0..4usize {
                            for j in 0..4usize {
                                let ql_byte =
                                    weight[offset + 64 * c + 32 * p + 16 * h + 4 * lane + j];
                                let low = if nib == 0 {
                                    ql_byte & 0x0f
                                } else {
                                    ql_byte >> 4
                                };
                                let qh_byte = weight[offset + 128 + 32 * c + 16 * h + 4 * lane + j];
                                let high = (qh_byte >> (2 * g)) & 0x03;
                                let w = i32::from(low | (high << 4)) - 32;
                                span_dot[lane] += w * i32::from(
                                    block.qs[128 * c + 32 * g + 16 * h + 4 * lane + j],
                                );
                            }
                        }
                        for lane in 0..4usize {
                            lanes[lane] += scale * span_dot[lane];
                        }
                    }
                }
            }
        }

        if BLOCK {
            sums[0] = d.mul_add(lanes.iter().sum::<i32>() as f32, sums[0]);
            continue;
        }
        // One fused multiply-add per lane per super-block, like vfmaq_n_f32.
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum = (lanes[lane] as f32).mul_add(d, *sum);
        }
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

/// Test vectors, for the parity tests below and for the device test in
/// `matmul_iq`: the same weights go to both.
#[cfg(test)]
pub(crate) mod vectors {
    use crate::ops::quant::{BlockQ8K, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE};

    /// A deterministic pseudo-random byte stream: the tests must not depend on
    /// a random-number generator's seed.
    pub(crate) fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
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

    /// `len` activations in [-1, 1).
    pub(crate) fn activations(seed: u64, len: usize) -> Vec<f32> {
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

    /// A finite f16 between 2^-11 and 2, either sign, keeping the sign and
    /// the mantissa bits of `raw`.
    ///
    /// One f16 bit pattern in thirty-two is an inf or a NaN, and with an inf
    /// or NaN scale the dot product does not exercise the rounding of an
    /// order at all, so a comparison on it says nothing about the order. The
    /// exponent is therefore kept in a finite range.
    fn usable_f16(raw: u16) -> u16 {
        let exponent = 4 + ((raw >> 10) & 0xf) % 12;
        (raw & 0x8000) | (exponent << 10) | (raw & 0x03ff)
    }

    /// `blocks` consecutive K-quant super-blocks of `block_size` bytes, with
    /// random nibbles, scales and minimums and finite f16 scales and
    /// minimums: nothing in them that a real tensor cannot hold, and every
    /// pattern of the quantized part in play.
    ///
    /// The f16 fields of Q4_K/Q5_K are the two first half-words of a block;
    /// Q2_K's are the `d`/`dmin` pair at 80/82, Q3_K's the `d` at 108 and
    /// Q6_K's the `d` at 208, so the byte offsets of a format's f16 fields
    /// are passed in.
    pub(crate) fn usable_weights_with_f16_fields(
        seed: u64,
        block_size: usize,
        blocks: usize,
        f16_fields: &[usize],
    ) -> Vec<u8> {
        let mut weights = pseudo_random_bytes(seed, block_size * blocks);
        for block in weights.chunks_mut(block_size) {
            for field in f16_fields {
                let raw = u16::from_le_bytes([block[*field], block[*field + 1]]);
                block[*field..*field + 2].copy_from_slice(&usable_f16(raw).to_le_bytes());
            }
        }
        weights
    }

    /// The Q4_K/Q5_K case of [`usable_weights_with_f16_fields`]: the scale
    /// and minimum pair is the first four bytes of the block.
    pub(crate) fn usable_weights(seed: u64, block_size: usize, blocks: usize) -> Vec<u8> {
        usable_weights_with_f16_fields(seed, block_size, blocks, &[0, 2])
    }

    /// The sum of the magnitudes of the F32 terms a Q5_K dot adds up: per
    /// super-block, the four class products and the correction.
    ///
    /// This is what a rounding error in the dot has to be measured against.
    /// An output whose terms cancel has a small error relative to its own
    /// value and a large one relative to these.
    pub(crate) fn q5_k_term_magnitudes(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
        use super::{q5_k_lane_partials, word_at};
        let mut terms = 0.0f32;
        for (index, block) in q8k.iter().enumerate() {
            let bytes = &weight[index * BLOCK_Q5K_SIZE..];
            let h0 = word_at(bytes, 0);
            let q5_scale = crate::ops::f16_to_f32(h0 as u16);
            let q5_min = crate::ops::f16_to_f32((h0 >> 16) as u16);
            let (partial, minimum_partial) = q5_k_lane_partials(bytes, &block.qs);
            let factor = block.d * q5_scale;
            for class in 0..4usize {
                let class_sum = partial[class] + partial[class + 4];
                terms += (class_sum as f32 * factor).abs();
            }
            let minimum_dot: i32 = minimum_partial.iter().sum();
            terms += ((-q5_min * block.d) * minimum_dot as f32).abs();
        }
        terms
    }

    /// The Q6_K analogue of [`q5_k_term_magnitudes`]: per super-block, the
    /// four lane products a software device's unfused `fma` may round twice.
    pub(crate) fn q6_k_term_magnitudes(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
        let mut terms = 0.0f32;
        for (index, block) in q8k.iter().enumerate() {
            let offset = index * BLOCK_Q6K_SIZE;
            let d = crate::ops::f16_to_f32(u16::from_le_bytes([
                weight[offset + 208],
                weight[offset + 209],
            ])) * block.d;
            // The four exact integer lane sums of the block, as the
            // transcription's `q6_k_shader_dot` computes them.
            let scales = &weight[offset + 192..offset + 208];
            let mut lanes = [0i32; 4];
            for c in 0..2usize {
                for g in 0..4usize {
                    for h in 0..2usize {
                        let scale = i32::from(scales[8 * c + 2 * g + h] as i8);
                        let mut span_dot = [0i32; 4];
                        for lane in 0..4usize {
                            for j in 0..4usize {
                                let byte =
                                    weight[offset + 64 * c + 32 * (g & 1) + 16 * h + 4 * lane + j];
                                let low = if g < 2 { byte & 0x0f } else { byte >> 4 };
                                let high = (weight[offset + 128 + 32 * c + 16 * h + 4 * lane + j]
                                    >> (2 * g))
                                    & 0x03;
                                let w = i32::from(low | (high << 4)) - 32;
                                span_dot[lane] += w * i32::from(
                                    block.qs[128 * c + 32 * g + 16 * h + 4 * lane + j],
                                );
                            }
                        }
                        for lane in 0..4usize {
                            lanes[lane] += scale * span_dot[lane];
                        }
                    }
                }
            }
            for lane in lanes {
                terms += (lane as f32 * d).abs();
            }
        }
        terms
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn k_pair_integer_dots_keep_negative_low_half_borrows_out_of_the_second_row() {
        // Q4_K and Q5_K accumulate eight terms before unpacking. Q6_K
        // accumulates four signed products. Include the full i8 range,
        // opposing signs, and cancellation within a tile.
        for (terms, min, max) in [(8, 0, 15), (8, 0, 31), (4, -32, 31)] {
            for w in min..=max {
                for x in -128i32..=127 {
                    for y in [-128i32, -1, 0, 1, 127] {
                        let mut pair = 0u32;
                        let mut expected = [0, 0];
                        for i in 0..terms {
                            let (a, b) = if i >= terms / 2 && y == 0 {
                                (-x.clamp(-127, 127), x)
                            } else {
                                (x, y)
                            };
                            let packed = (a as u32).wrapping_add((b as u32) << 16);
                            pair = pair.wrapping_add(packed.wrapping_mul(w as u32));
                            expected[0] += a * w;
                            expected[1] += b * w;
                            assert_eq!(
                                [pair as i16 as i32, (pair.wrapping_add(0x8000) as i32) >> 16],
                                expected
                            );
                        }
                    }
                }
            }
        }
    }

    use super::vectors::{
        activations, pseudo_random_bytes, usable_weights, usable_weights_with_f16_fields,
    };
    use super::{
        q2_k_shader_dot, q3_k_shader_dot, q4_k_cooperative_shader_dot, q4_k_lane_partials,
        q4_k_row_shader_dot, q4_k_tiled_shader_dot, q5_k_cooperative_shader_dot,
        q5_k_lane_partials, q5_k_row_shader_dot, q5_k_tiled_shader_dot, q6_k_shader_dot, word_at,
    };
    use crate::ops::quant::kquant_i32_first::{
        vec_dot_q4k_q8k_i32_first, vec_dot_q5k_q8k_i32_first, vec_dot_q6k_q8k_i32_first,
    };
    use crate::ops::quant::{
        quantize_row_q8_k, vec_dot_q2k_q8k_scalar, vec_dot_q3k_q8k_scalar, BlockQ8K,
        BLOCK_Q2K_SIZE, BLOCK_Q3K_SIZE, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE,
    };

    // ---- the tie to the shader source ----

    fn is_identifier(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || byte == b'_'
    }

    /// Whether `needle` occurs in `text` as a whole identifier.
    fn contains_identifier(text: &str, needle: &str) -> bool {
        let bytes = text.as_bytes();
        text.match_indices(needle).any(|(at, _)| {
            (at == 0 || !is_identifier(bytes[at - 1]))
                && !bytes
                    .get(at + needle.len())
                    .is_some_and(|byte| is_identifier(*byte))
        })
    }

    /// The F32 names of a shader: the identifiers declared with a
    /// floating-point type, which includes the helper that returns one.
    ///
    /// The vector types count too: the paired K-quant kernel keeps its two
    /// lanes in a `vec2`, so its accumulators are vector-typed and a
    /// `float`-only scan would not see them (COMPLETED_NOTES §1.14).
    fn float_names(text: &str) -> Vec<&str> {
        let mut names = Vec::new();
        for keyword in ["float", "vec2", "vec3", "vec4"] {
            let mut rest = text;
            let mut consumed = 0usize;
            while let Some(at) = rest.find(keyword) {
                let at = consumed + at;
                consumed = at + keyword.len();
                rest = &text[consumed..];
                let bytes = text.as_bytes();
                if at > 0 && is_identifier(bytes[at - 1]) {
                    continue;
                }
                if rest
                    .as_bytes()
                    .first()
                    .is_some_and(|byte| is_identifier(*byte))
                {
                    continue;
                }
                let candidate = rest.trim_start();
                let end = candidate
                    .bytes()
                    .position(|byte| !is_identifier(byte))
                    .unwrap_or(candidate.len());
                if end > 0 && !candidate.starts_with(|c: char| c.is_ascii_digit()) {
                    names.push(&candidate[..end]);
                }
            }
        }
        names
    }

    /// Every line of a shader that touches an F32 value, in source order:
    /// a line that holds the keyword `float`, one of the conversion builtins,
    /// or a name declared `float`. Comments are ignored.
    fn float_statements(source: &str) -> Vec<String> {
        let text = source
            .lines()
            .map(|line| line.split_once("//").map_or(line, |(code, _)| code))
            .collect::<Vec<_>>()
            .join("\n");
        let names = float_names(&text);
        text.lines()
            .map(str::trim)
            .filter(|line| {
                !line.is_empty()
                    && (contains_identifier(line, "float")
                        || ["float(", "fma(", "uintBitsToFloat(", "floatBitsToUint("]
                            .iter()
                            .any(|builtin| line.contains(builtin))
                        || names.iter().any(|name| contains_identifier(line, name)))
            })
            .map(str::to_owned)
            .collect()
    }

    /// A change to a shader's F32-level lines that alters the order of the
    /// F32 operations.
    enum Mutation {
        /// Two statements trade places.
        Swap(&'static str, &'static str),
        /// One statement is rewritten in place.
        Rewrite(&'static str, &'static str),
        /// One statement disappears into the next one, which is rewritten.
        Fuse {
            gone: &'static str,
            into: &'static str,
            fused: &'static str,
        },
    }

    impl Mutation {
        fn describe(&self) -> String {
            match self {
                Mutation::Swap(first, second) => format!("`{first}` and `{second}` trade places"),
                Mutation::Rewrite(statement, into) => format!("`{statement}` becomes `{into}`"),
                Mutation::Fuse { gone, into, fused } => {
                    format!("`{gone}` is folded into `{into}`, which becomes `{fused}`")
                }
            }
        }

        /// Applied to the shader's lines; a target that is not there is a
        /// mistake in the mutation, not a pass.
        fn apply(&self, lines: &mut [String]) {
            let position = |statement: &str| {
                lines
                    .iter()
                    .position(|line| line.trim() == statement)
                    .unwrap_or_else(|| panic!("no statement {statement:?} to mutate"))
            };
            match self {
                Mutation::Swap(first, second) => {
                    let (a, b) = (position(first), position(second));
                    lines.swap(a, b);
                }
                Mutation::Rewrite(statement, into) => {
                    lines[position(statement)] = (*into).to_string()
                }
                Mutation::Fuse { gone, into, fused } => {
                    let (gone_at, into_at) = (position(gone), position(into));
                    lines[gone_at].clear();
                    lines[into_at] = (*fused).to_string();
                }
            }
        }
    }

    // The lines the transcriptions were derived from. A name is given to a
    // statement that a mutation also names, so that the two cannot drift.

    /// The decode helper, the same line in the four row and cooperative
    /// shaders. It is exact for every finite f16 -- both of its branches scale
    /// an exactly representable mantissa by a power of two -- which is what
    /// lets the transcriptions decode with the CPU's `f16_to_f32`.
    const F16_DECODE: &str = concat!(
        "float f16_decode(uint bits) { uint sign = (bits >> 15u) & 1u; ",
        "int exponent = int((bits >> 10u) & 0x1fu); uint mantissa = bits & 0x3ffu; ",
        "float value = exponent == 0 ? float(mantissa) * exp2(-24.0) : ",
        "(exponent == 31 ? 0.0 : (1.0 + float(mantissa) / 1024.0) * exp2(float(exponent - 15))); ",
        "return sign == 0u ? value : -value; }"
    );
    const ROW_STORE: &str = concat!(
        "arena.data[output_word + token_row * output_stride + row + ",
        "(all_expert_slots ? expert_slot * rows : 0u)] = floatBitsToUint(sum);"
    );
    const COOPERATIVE_STORE: &str = ROW_STORE;
    const ROW_Q8_SCALE: &str = concat!(
        "precise float q8_scale = uintBitsToFloat(arena.data[pc.scales_word ",
        "+ token_row * pc.scales_stride + block]);"
    );
    const COOPERATIVE_Q5_Q8_SCALE: &str = concat!(
        "q8_scale = uintBitsToFloat(arena.data[pc.scales_word ",
        "+ activation_row * pc.scales_stride + block]);"
    );
    const EXPERT_ROW_Q8_SCALE: &str = concat!(
        "precise float q8_scale = uintBitsToFloat(arena.data[pc.scales_word ",
        "+ activation_row * pc.scales_stride + block]);"
    );

    const Q4_TOTAL_ZERO: &str = "precise float block_total = 0.0;";
    const Q4_FACTOR: &str = "precise float factor = q8_scale * q4_scale;";
    const Q4_MAIN_TERM: &str = "precise float main_term = factor * float(main_dot);";
    const Q4_MINIMUM_TERM: &str =
        "precise float minimum_term = (-q4_min * q8_scale) * float(minimum_dot);";
    const Q4_ADD_MINIMUM: &str = "block_total = block_total + minimum_term;";
    const Q4_ADD_MAIN: &str = "block_total = block_total + main_term;";
    const Q4_SUM: &str = "precise float sum = block_total;";

    /// The paired K-quant kernel's F32 lines, in source order.
    ///
    /// The kernel keeps its two lanes in a `vec2`, so its accumulators are
    /// vector-typed. The order is the per-slot kernel's: the factor is
    /// rounded, the product with the integer sum is rounded, and only then
    /// is it added to the total -- three roundings, where a fused
    /// multiply-add would fold the last two into one (COMPLETED_NOTES §1.14).
    const PAIRS_STATEMENTS: &[&str] = &[
        "shared vec2 streams[64];",
        "vec2 total = vec2(0);",
        "vec2 correction = vec2(0);",
        "vec2 scale = uintBitsToFloat(load_pair(",
        "float d = unpackHalf2x16(word(slot, base + 52u))[block & 1u];",
        "total = fma(d * scale, vec2(main_sum), total);",
        "vec2 factors = unpackHalf2x16(word(slot, base));",
        "total = fma(factors.x * scale, vec2(main_sum), total);",
        "precise vec2 minimum_factor = -factors.y * scale;",
        "precise vec2 minimum_term = minimum_factor * vec2(minimum);",
        "total = total + minimum_term;",
        "precise vec2 factor = factors.x * scale;",
        "precise vec2 main_term = factor * vec2(main_sum);",
        "total = total + main_term;",
        "precise vec2 minimum_factor = -factors.y * scale;",
        "precise vec2 minimum_term = minimum_factor * vec2(minimum);",
        "correction = correction + minimum_term;",
        "streams[invocation] = total;",
        "total = (total + streams[invocation + 1u])",
        "+ (streams[invocation + 2u] + streams[invocation + 3u]);",
        "total += correction;",
        "arena.data[dest + item * stride] = floatBitsToUint(total.x);",
        "if (paired) arena.data[dest + mate * stride] = floatBitsToUint(total.y);",
    ];

    /// The changes to the paired kernel's order that the tie has to reject.
    ///
    /// The first two are the two roundings the fused multiply-add would have
    /// folded -- the shape the kernel used before the pairs fix (COMPLETED_NOTES
    /// §1.14). The third swaps
    /// the order of the two terms the per-slot kernel adds in.
    const PAIRS_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(
            "total = total + minimum_term;",
            "total = fma(minimum_factor, vec2(minimum), total);",
        ),
        Mutation::Rewrite(
            "total = total + main_term;",
            "total = fma(factor, vec2(main_sum), total);",
        ),
        Mutation::Swap(
            "total = total + minimum_term;",
            "total = total + main_term;",
        ),
    ];

    // The ordinary branch retains its existing shared order. Track the
    // dense block-reduction alternative in the same shader, including its FMAs.
    const Q4_BLOCK_MIN: &str =
        "block_total = fma(-q4_min * q8_scale, float(minimum_dot), block_total);";
    const Q4_BLOCK_MAIN: &str = "block_total = fma(factor, float(main_dot), block_total);";
    const Q4_ROW_STATEMENTS: &[&str] = &[
        F16_DECODE,
        Q4_TOTAL_ZERO,
        "precise float q4_scale = f16_decode(h0 & 0xffffu);",
        "precise float q4_min = f16_decode(h0 >> 16u);",
        EXPERT_ROW_Q8_SCALE,
        Q4_FACTOR,
        Q4_MAIN_TERM,
        Q4_MINIMUM_TERM,
        Q4_BLOCK_MIN,
        Q4_BLOCK_MAIN,
        Q4_ADD_MINIMUM,
        Q4_ADD_MAIN,
        Q4_SUM,
        ROW_STORE,
    ];
    const Q4_COOPERATIVE_STATEMENTS: &[&str] = &[
        F16_DECODE,
        Q4_TOTAL_ZERO,
        "precise float q4_scale = 0.0;",
        "precise float q4_min = 0.0;",
        "precise float q8_scale = uintBitsToFloat(arena.data[pc.scales_word",
        "q4_scale = f16_decode(h0 & 0xffffu);",
        "q4_min = f16_decode(h0 >> 16u);",
        Q4_FACTOR,
        Q4_MAIN_TERM,
        Q4_MINIMUM_TERM,
        Q4_ADD_MINIMUM,
        Q4_ADD_MAIN,
        Q4_SUM,
        COOPERATIVE_STORE,
    ];

    const Q5_MINIMUM_FACTOR: &str = "precise float minimum_factor = -q5_min * q8_scale;";
    const Q5_MINIMUM_TERM: &str =
        "precise float minimum_term = minimum_factor * float(minimum_dot);";
    const Q5_ROW_FMA: &str =
        "else sums[position_class] = fma(float(class_sum), factor, sums[position_class]);";
    const Q5_ROW_CORRECTION: &str = "correction = correction + (blockwise ? fma(factor, float(main_dot), minimum_term) : minimum_term);";
    const Q5_ROW_SUM: &str = "precise float sum = correction + (s01 + s23);";
    const Q5_COOPERATIVE_FMA: &str = "class_acc = fma(float(class_total), factor, class_acc);";
    const Q5_COOPERATIVE_ADD: &str = "correction_acc = correction_acc + minimum_term;";
    const Q5_COOPERATIVE_SUM: &str = "precise float sum = corrections[row_base] + (s01 + s23);";

    const Q5_ROW_STATEMENTS: &[&str] = &[
        F16_DECODE,
        "precise float sums[4] = float[4](0.0, 0.0, 0.0, 0.0);",
        "precise float correction = 0.0;",
        "precise float q5_scale = f16_decode(h0 & 0xffffu);",
        "precise float q5_min = f16_decode(h0 >> 16u);",
        EXPERT_ROW_Q8_SCALE,
        "precise float factor = q8_scale * q5_scale;",
        Q5_ROW_FMA,
        Q5_MINIMUM_FACTOR,
        Q5_MINIMUM_TERM,
        Q5_ROW_CORRECTION,
        "precise float s01 = sums[0] + sums[1];",
        "precise float s23 = sums[2] + sums[3];",
        Q5_ROW_SUM,
        ROW_STORE,
    ];
    const Q5_COOPERATIVE_STATEMENTS: &[&str] = &[
        F16_DECODE,
        "shared float class_sums[64];",
        "shared float corrections[64];",
        "precise float class_acc = 0.0;",
        "precise float correction_acc = 0.0;",
        "precise float factor = 0.0;",
        "precise float q5_min = 0.0;",
        "precise float q8_scale = 0.0;",
        "precise float q5_scale = f16_decode(h0 & 0xffffu);",
        "q5_min = f16_decode(h0 >> 16u);",
        COOPERATIVE_Q5_Q8_SCALE,
        "factor = q8_scale * q5_scale;",
        Q5_COOPERATIVE_FMA,
        Q5_MINIMUM_FACTOR,
        Q5_MINIMUM_TERM,
        Q5_COOPERATIVE_ADD,
        "if (lane < 4u) class_sums[row_base + lane] = class_acc;",
        "if (lane == 0u) corrections[row_base] = correction_acc;",
        "precise float s01 = class_sums[row_base] + class_sums[row_base + 1u];",
        "precise float s23 = class_sums[row_base + 2u] + class_sums[row_base + 3u];",
        Q5_COOPERATIVE_SUM,
        COOPERATIVE_STORE,
    ];

    const TILED_Q5_FMA: &str = concat!(
        "sums[t * 4u + position_class] = fma(float(class_sum), d_scaled, ",
        "sums[t * 4u + position_class]);"
    );
    const TILED_Q5_ADD: &str = "correction[t] = correction[t] + correction_term;";
    const TILED_Q4_ADD_MAIN: &str = "total[t] = total[t] + main_term;";
    const TILED_Q4_MAIN_TERM: &str = "precise float main_term = d_scaled * float(main_sum);";

    const Q4_TILED_STATEMENTS: &[&str] = &[
        "shared float scale_stage[MAX_TOKENS * CHUNK_BLOCKS];",
        "float f16_decode(uint bits) {",
        "float value;",
        "value = (float(mantissa) / 1024.0) * exp2(-14.0);",
        "value = (1.0 + float(mantissa) / 1024.0) * exp2(float(exponent - 15));",
        "return sign == 0u ? value : -value;",
        "precise float total[MAX_TOKENS];",
        "total[i] = 0.0;",
        "scale_stage[t * CHUNK_BLOCKS + index] =",
        "uintBitsToFloat(arena.data[pc.scales_word + scale_base + index]);",
        "float d = f16_decode(weight_word_at(slot, byte_offset) & 0xffffu);",
        "float dmin = f16_decode((weight_word_at(slot, byte_offset) >> 16u) & 0xffffu);",
        "float q8_scale = scale_stage[t * CHUNK_BLOCKS + b];",
        "precise float d_scaled = d * q8_scale;",
        "precise float dmin_scaled = dmin * q8_scale;",
        "precise float min_term = dmin_scaled * float(min_sum);",
        TILED_Q4_MAIN_TERM,
        "total[t] = total[t] - min_term;",
        TILED_Q4_ADD_MAIN,
        "floatBitsToUint(total[t]);",
    ];
    const Q5_TILED_STATEMENTS: &[&str] = &[
        "shared float scale_stage[MAX_TOKENS * CHUNK_BLOCKS];",
        "float f16_decode(uint bits) {",
        "float value;",
        "value = (float(mantissa) / 1024.0) * exp2(-14.0);",
        "value = (1.0 + float(mantissa) / 1024.0) * exp2(float(exponent - 15));",
        "return sign == 0u ? value : -value;",
        "precise float sums[MAX_TOKENS * 4u];",
        "precise float correction[MAX_TOKENS];",
        "sums[i] = 0.0;",
        "correction[i] = 0.0;",
        "scale_stage[t * CHUNK_BLOCKS + index] =",
        "uintBitsToFloat(arena.data[pc.scales_word + scale_base + index]);",
        "float d = f16_decode(weight_word_at(slot, byte_offset) & 0xffffu);",
        "float dmin = -f16_decode((weight_word_at(slot, byte_offset) >> 16u) & 0xffffu);",
        "float q8_scale = scale_stage[t * CHUNK_BLOCKS + b];",
        "precise float d_scaled = d * q8_scale;",
        TILED_Q5_FMA,
        "precise float dmin_scaled = dmin * q8_scale;",
        "precise float correction_term = dmin_scaled * float(min_sum);",
        TILED_Q5_ADD,
        "precise float s0 = sums[t * 4u + 0u] + sums[t * 4u + 1u];",
        "precise float s1 = sums[t * 4u + 2u] + sums[t * 4u + 3u];",
        "precise float main_val = s0 + s1;",
        "floatBitsToUint(correction[t] + main_val);",
    ];

    // ---- the mutations the tie has to reject ----

    /// The lanes are converted to F32 before they are summed instead of after.
    const Q4_ROW_LANES_FIRST: &str = concat!(
        "precise float main_term = factor * (float(partial[0]) + float(partial[1]) + ",
        "float(partial[2]) + float(partial[3]) + float(partial[4]) + float(partial[5]) + ",
        "float(partial[6]) + float(partial[7]));"
    );
    const Q4_COOPERATIVE_LANES_FIRST: &str = concat!(
        "precise float main_term = factor * (float(main_parts[row_base]) + ",
        "float(main_parts[row_base + 1u]) + float(main_parts[row_base + 2u]) + ",
        "float(main_parts[row_base + 3u]) + float(main_parts[row_base + 4u]) + ",
        "float(main_parts[row_base + 5u]) + float(main_parts[row_base + 6u]) + ",
        "float(main_parts[row_base + 7u]));"
    );
    const Q4_MINIMUM_REASSOCIATED: &str = concat!(
        "precise float minimum_term = ",
        "-q4_min * (q8_scale * float(minimum_dot));"
    );
    const Q5_ROW_LANES_SEPARATE: &str = concat!(
        "sums[position_class] = sums[position_class] + ",
        "float(partial[position_class]) * factor + float(partial[position_class + 4u]) * factor;"
    );
    const Q5_COOPERATIVE_LANES_SEPARATE: &str = concat!(
        "class_acc = class_acc + float(main_parts[row_base + lane]) * factor + ",
        "float(main_parts[row_base + lane + 4u]) * factor;"
    );

    const Q4_ROW_MUTATIONS: &[Mutation] = &[
        Mutation::Swap(Q4_BLOCK_MIN, Q4_BLOCK_MAIN),
        Mutation::Swap(Q4_ADD_MINIMUM, Q4_ADD_MAIN),
        Mutation::Fuse {
            gone: Q4_ADD_MINIMUM,
            into: Q4_ADD_MAIN,
            fused: "block_total = block_total + (minimum_term + main_term);",
        },
        Mutation::Fuse {
            gone: Q4_MAIN_TERM,
            into: Q4_ADD_MAIN,
            fused: "block_total = fma(factor, float(main_dot), block_total);",
        },
        Mutation::Rewrite(Q4_MAIN_TERM, Q4_ROW_LANES_FIRST),
        Mutation::Rewrite(Q4_MINIMUM_TERM, Q4_MINIMUM_REASSOCIATED),
    ];
    const Q4_COOPERATIVE_MUTATIONS: &[Mutation] = &[
        Mutation::Swap(Q4_ADD_MINIMUM, Q4_ADD_MAIN),
        Mutation::Fuse {
            gone: Q4_ADD_MINIMUM,
            into: Q4_ADD_MAIN,
            fused: "block_total = block_total + (minimum_term + main_term);",
        },
        Mutation::Fuse {
            gone: Q4_MAIN_TERM,
            into: Q4_ADD_MAIN,
            fused: "block_total = fma(factor, float(main_dot), block_total);",
        },
        Mutation::Rewrite(Q4_MAIN_TERM, Q4_COOPERATIVE_LANES_FIRST),
        Mutation::Rewrite(Q4_MINIMUM_TERM, Q4_MINIMUM_REASSOCIATED),
    ];
    const Q5_ROW_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(
            Q5_ROW_FMA,
            concat!(
                "sums[position_class] = sums[position_class] + ",
                "float(class_sum) * factor;"
            ),
        ),
        Mutation::Rewrite(
            Q5_ROW_CORRECTION,
            "correction = fma(minimum_factor, float(minimum_dot), correction);",
        ),
        Mutation::Rewrite(Q5_ROW_SUM, "precise float sum = (correction + s01) + s23;"),
        Mutation::Rewrite(Q5_ROW_FMA, Q5_ROW_LANES_SEPARATE),
    ];
    const Q5_COOPERATIVE_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(
            Q5_COOPERATIVE_FMA,
            "class_acc = class_acc + float(class_total) * factor;",
        ),
        Mutation::Rewrite(
            Q5_COOPERATIVE_ADD,
            "correction_acc = fma(minimum_factor, float(minimum_dot), correction_acc);",
        ),
        Mutation::Rewrite(
            Q5_COOPERATIVE_SUM,
            "precise float sum = (corrections[row_base] + s01) + s23;",
        ),
        Mutation::Rewrite(Q5_COOPERATIVE_FMA, Q5_COOPERATIVE_LANES_SEPARATE),
    ];
    const Q4_TILED_MUTATIONS: &[Mutation] = &[
        Mutation::Swap("total[t] = total[t] - min_term;", TILED_Q4_ADD_MAIN),
        Mutation::Fuse {
            gone: TILED_Q4_MAIN_TERM,
            into: TILED_Q4_ADD_MAIN,
            fused: "total[t] = fma(d_scaled, float(main_sum), total[t]);",
        },
    ];
    const Q5_TILED_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(
            TILED_Q5_FMA,
            concat!(
                "sums[t * 4u + position_class] = sums[t * 4u + position_class] + ",
                "float(class_sum) * d_scaled;"
            ),
        ),
        Mutation::Rewrite(
            TILED_Q5_ADD,
            "correction[t] = fma(dmin_scaled, float(min_sum), correction[t]);",
        ),
    ];

    // The statements of the Q2_K/Q3_K/Q6_K row shaders, and the mutations
    // the tie has to reject for them. Their `q8()`/`i8()` helper lines hold a
    // local `uint value`/`value` whose name the f16 decode helper declares as
    // a float, so the extractor lists those lines too; they are pinned for
    // the same reason as every other line.

    /// The single accumulator of the Q2_K/Q3_K row shaders.
    const TOTAL_ZERO: &str = "precise float total = 0.0;";

    // All-slot dispatch changes only the Q8 source row and output address.
    // Gate and up read the token row, down reads the token/rank row.
    // The scalar accumulation order remains identical in both cases.
    const ROUTED_Q8: &str = concat!(
        "int q8(uint index) { uint value = (arena.data[pc.q8_word ",
        "+ routed_activation_row() * pc.q8_stride + (index >> 2u)] ",
        ">> ((index & 3u) * 8u)) & 0xffu; return value >= 128u ? int(value) - 256 : ",
        "int(value); }"
    );
    const ROUTED_ROW_STORE: &str = concat!(
        "arena.data[output_word + routed_output_offset(rows, out_stride) + row] ",
        "= floatBitsToUint(total);"
    );
    const Q2_ADD_AUX: &str = "total += d * float(aux32[l]);";
    const Q2_SUB_MINIMUM: &str = "total -= dmin * q8_scale * float(sumi);";
    const Q2_ROW_STATEMENTS: &[&str] = &[
        F16_DECODE,
        ROUTED_Q8,
        TOTAL_ZERO,
        ROW_Q8_SCALE,
        "precise float d = f16_decode(wshort(slot, rb + 80u) & 0xffffu) * q8_scale;",
        "precise float dmin = f16_decode(wshort(slot, rb + 82u) & 0xffffu);",
        Q2_ADD_AUX,
        Q2_SUB_MINIMUM,
        ROUTED_ROW_STORE,
    ];
    const Q2_ROW_MUTATIONS: &[Mutation] = &[
        Mutation::Swap(Q2_ADD_AUX, Q2_SUB_MINIMUM),
        Mutation::Rewrite(Q2_ADD_AUX, "total = fma(d, float(aux32[l]), total);"),
        Mutation::Rewrite(Q2_SUB_MINIMUM, "total -= dmin * (q8_scale * float(sumi));"),
    ];

    const Q3_D: &str =
        "precise float d = f16_decode(wshort(slot, rb + 108u) & 0xffffu) * q8_scale;";
    const Q3_ADD_AUX: &str = "total += d * float(aux32[l]);";
    const Q3_ROW_STATEMENTS: &[&str] = &[
        F16_DECODE,
        ROUTED_Q8,
        TOTAL_ZERO,
        ROW_Q8_SCALE,
        Q3_D,
        Q3_ADD_AUX,
        ROUTED_ROW_STORE,
    ];
    const Q3_ROW_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(Q3_ADD_AUX, "total = fma(d, float(aux32[l]), total);"),
        Mutation::Fuse {
            gone: Q3_D,
            into: Q3_ADD_AUX,
            fused: concat!(
                "total += f16_decode(wshort(slot, rb + 108u) & 0xffffu) * q8_scale ",
                "* float(aux32[l]);"
            ),
        },
    ];

    /// The two-line Q6_K statement that decodes the block scale, and the two
    /// lines of the `vaddvq_f32`-shaped pairwise tree.
    const Q6_SCALE_FIRST: &str = "scale = f16_decode(scale_byte0 | (scale_byte1 << 8u))";
    const Q6_SCALE_SECOND: &str =
        "* uintBitsToFloat(arena.data[pc.scales_word + activation_row * pc.scales_stride + block]);";
    const Q6_FMA: &str = "else sum = fma(scale, float(acc), sum);";
    const Q6_BLOCK_FMA: &str = "sum = fma(scale, float(total), sum);";
    const Q6_TREE_FIRST: &str =
        "precise float result = (partial_sums[invocation] + partial_sums[invocation + 1u])";
    const Q6_TREE_SECOND: &str =
        "+ (partial_sums[invocation + 2u] + partial_sums[invocation + 3u]);";
    const Q6_ROW_STATEMENTS: &[&str] = &[
        F16_DECODE,
        "int i8(uint value) { return value >= 128u ? int(value) - 256 : int(value); }",
        "shared float partial_sums[64];",
        "precise float sum = 0.0;",
        "precise float scale = 0.0;",
        Q6_SCALE_FIRST,
        Q6_SCALE_SECOND,
        Q6_FMA,
        Q6_BLOCK_FMA,
        "partial_sums[invocation] = sum;",
        Q6_TREE_FIRST,
        Q6_TREE_SECOND,
        concat!(
            "arena.data[output_word + token_row * output_stride + row + ",
            "(all_expert_slots ? expert_slot * rows : 0u)] = floatBitsToUint(result);"
        ),
    ];
    const Q6_ROW_MUTATIONS: &[Mutation] = &[
        Mutation::Rewrite(Q6_BLOCK_FMA, "sum += scale * float(total);"),
        Mutation::Rewrite(Q6_FMA, "sum += scale * float(acc);"),
        Mutation::Rewrite(
            Q6_TREE_SECOND,
            "+ partial_sums[invocation + 2u] + partial_sums[invocation + 3u];",
        ),
    ];

    /// One shader, its transcription, the F32-level lines the transcription
    /// was derived from, and the changes to them the tie has to reject.
    struct Transcription {
        shader: &'static str,
        source: &'static str,
        block_size: usize,
        /// The byte offsets of the format's f16 fields inside a block, which
        /// the finite-scale family of the matrix test has to keep finite.
        f16_fields: &'static [usize],
        reference: fn(&[u8], &[BlockQ8K]) -> f32,
        dot: fn(&[u8], &[BlockQ8K]) -> f32,
        float_statements: &'static [&'static str],
        mutations: &'static [Mutation],
    }

    const TRANSCRIPTIONS: [Transcription; 14] = [
        Transcription {
            shader: "q2_k_matmul.comp",
            source: include_str!("../../shaders/glsl/q2_k_matmul.comp"),
            block_size: BLOCK_Q2K_SIZE,
            f16_fields: &[80, 82],
            reference: vec_dot_q2k_q8k_scalar,
            dot: q2_k_shader_dot,
            float_statements: Q2_ROW_STATEMENTS,
            mutations: Q2_ROW_MUTATIONS,
        },
        Transcription {
            shader: "q3_k_matmul.comp",
            source: include_str!("../../shaders/glsl/q3_k_matmul.comp"),
            block_size: BLOCK_Q3K_SIZE,
            f16_fields: &[108],
            // Q3_K's shader stays on the scalar order; the aarch64 dotprod
            // fast path is the documented ≤1 ULP exception, not this reference.
            reference: vec_dot_q3k_q8k_scalar,
            dot: q3_k_shader_dot,
            float_statements: Q3_ROW_STATEMENTS,
            mutations: Q3_ROW_MUTATIONS,
        },
        Transcription {
            shader: "q6_k_matmul.comp",
            source: include_str!("../../shaders/glsl/q6_k_matmul.comp"),
            block_size: BLOCK_Q6K_SIZE,
            f16_fields: &[208],
            reference: vec_dot_q6k_q8k_i32_first,
            dot: q6_k_shader_dot,
            float_statements: Q6_ROW_STATEMENTS,
            mutations: Q6_ROW_MUTATIONS,
        },
        Transcription {
            shader: "q4_k_matmul.comp",
            source: include_str!("../../shaders/glsl/q4_k_matmul.comp"),
            block_size: BLOCK_Q4K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q4k_q8k_i32_first,
            dot: q4_k_row_shader_dot,
            float_statements: Q4_ROW_STATEMENTS,
            mutations: Q4_ROW_MUTATIONS,
        },
        Transcription {
            shader: "q4_k_matmul_cooperative.comp",
            source: include_str!("../../shaders/glsl/q4_k_matmul_cooperative.comp"),
            block_size: BLOCK_Q4K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q4k_q8k_i32_first,
            dot: q4_k_cooperative_shader_dot,
            float_statements: Q4_COOPERATIVE_STATEMENTS,
            mutations: Q4_COOPERATIVE_MUTATIONS,
        },
        Transcription {
            shader: "q4_k_matmul_cooperative_direct.comp",
            source: include_str!("../../shaders/glsl/q4_k_matmul_cooperative_direct.comp"),
            block_size: BLOCK_Q4K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q4k_q8k_i32_first,
            dot: q4_k_cooperative_shader_dot,
            float_statements: Q4_COOPERATIVE_STATEMENTS,
            mutations: Q4_COOPERATIVE_MUTATIONS,
        },
        Transcription {
            shader: "q5_k_matmul_cooperative_direct.comp",
            source: include_str!("../../shaders/glsl/q5_k_matmul_cooperative_direct.comp"),
            block_size: BLOCK_Q5K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q5k_q8k_i32_first,
            dot: q5_k_cooperative_shader_dot,
            float_statements: Q5_COOPERATIVE_STATEMENTS,
            mutations: Q5_COOPERATIVE_MUTATIONS,
        },
        Transcription {
            shader: "q5_k_matmul.comp",
            source: include_str!("../../shaders/glsl/q5_k_matmul.comp"),
            block_size: BLOCK_Q5K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q5k_q8k_i32_first,
            dot: q5_k_row_shader_dot,
            float_statements: Q5_ROW_STATEMENTS,
            mutations: Q5_ROW_MUTATIONS,
        },
        Transcription {
            shader: "q5_k_matmul_cooperative.comp",
            source: include_str!("../../shaders/glsl/q5_k_matmul_cooperative.comp"),
            block_size: BLOCK_Q5K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q5k_q8k_i32_first,
            dot: q5_k_cooperative_shader_dot,
            float_statements: Q5_COOPERATIVE_STATEMENTS,
            mutations: Q5_COOPERATIVE_MUTATIONS,
        },
        Transcription {
            shader: "q4_k_matmul_tiled_dp4a.comp",
            source: include_str!("../../shaders/glsl/q4_k_matmul_tiled_dp4a.comp"),
            block_size: BLOCK_Q4K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q4k_q8k_i32_first,
            dot: q4_k_tiled_shader_dot,
            float_statements: Q4_TILED_STATEMENTS,
            mutations: Q4_TILED_MUTATIONS,
        },
        Transcription {
            shader: "q5_k_matmul_tiled_dp4a.comp",
            source: include_str!("../../shaders/glsl/q5_k_matmul_tiled_dp4a.comp"),
            block_size: BLOCK_Q5K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q5k_q8k_i32_first,
            dot: q5_k_tiled_shader_dot,
            float_statements: Q5_TILED_STATEMENTS,
            mutations: Q5_TILED_MUTATIONS,
        },
        Transcription {
            shader: "k_pairs.glsl (K_BITS=4)",
            source: include_str!("../../shaders/glsl/k_pairs.glsl"),
            block_size: BLOCK_Q4K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q4k_q8k_i32_first,
            dot: q4_k_row_shader_dot,
            float_statements: PAIRS_STATEMENTS,
            mutations: PAIRS_MUTATIONS,
        },
        Transcription {
            shader: "k_pairs.glsl (K_BITS=5)",
            source: include_str!("../../shaders/glsl/k_pairs.glsl"),
            block_size: BLOCK_Q5K_SIZE,
            f16_fields: &[0, 2],
            reference: vec_dot_q5k_q8k_i32_first,
            dot: q5_k_row_shader_dot,
            float_statements: PAIRS_STATEMENTS,
            mutations: PAIRS_MUTATIONS,
        },
        Transcription {
            shader: "k_pairs.glsl (K_BITS=6)",
            source: include_str!("../../shaders/glsl/k_pairs.glsl"),
            block_size: BLOCK_Q6K_SIZE,
            f16_fields: &[208],
            reference: vec_dot_q6k_q8k_i32_first,
            dot: q6_k_shader_dot,
            float_statements: PAIRS_STATEMENTS,
            mutations: PAIRS_MUTATIONS,
        },
    ];

    // ---- the matrix ----

    /// Every transcription has to agree with the shared order: bit for bit on
    /// weights whose scales are finite, and on the raw byte stream the same
    /// value, or a NaN on both sides.
    ///
    /// The comparison is against the reference, not against a CPU kernel, so
    /// the test runs on every architecture: the reference *is* the order, and
    /// the CPU kernels are checked against it separately.
    ///
    /// The raw stream is where one f16 in thirty-two is an inf or a NaN, and
    /// the sign of a NaN that comes out of an operation is not specified: the
    /// reference negates the block minimum before it multiplies, and LLVM
    /// turns the transcription's "add the negated term" into a subtraction of
    /// the term, which leaves a NaN operand's sign alone. Two NaNs therefore
    /// count as a match there -- such a block does not exercise the rounding
    /// of an order anyway. The finite family is where every bit has to agree,
    /// and its result is asserted finite so that the comparison is never
    /// vacuous.
    #[test]
    fn blockwise_k_projections_stay_close_to_the_same_quantized_dots() {
        for t in &TRANSCRIPTIONS {
            let reduce: fn(&[u8], &[BlockQ8K]) -> f32 = match t.shader {
                "q4_k_matmul.comp" => super::q4_k_row_shader_dot_impl::<true>,
                "q5_k_matmul.comp" => super::q5_k_row_shader_dot_impl::<true>,
                "q6_k_matmul.comp" => super::q6_k_shader_dot_impl::<true>,
                _ => continue,
            };
            for seed in 1..=6 {
                let activations = quantize_row_q8_k(&activations(seed, 256 * 4));
                let weights = usable_weights_with_f16_fields(seed, t.block_size, 4, t.f16_fields);
                let expected = (t.reference)(&weights, &activations);
                let result = reduce(&weights, &activations);
                assert!(
                    (result - expected).abs() <= 1e-3 * expected.abs().max(1.0),
                    "{}: {result} vs {expected}",
                    t.shader
                );
            }
        }
    }

    #[test]
    fn every_transcription_matches_the_shared_order_bit_for_bit() {
        for transcription in &TRANSCRIPTIONS {
            for seed in 1..=6u64 {
                let input = activations(seed, 256 * 4);
                let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
                let families = [
                    (
                        "raw weights",
                        pseudo_random_bytes(seed, transcription.block_size * 4),
                        false,
                    ),
                    (
                        "finite scales",
                        usable_weights_with_f16_fields(
                            seed,
                            transcription.block_size,
                            4,
                            transcription.f16_fields,
                        ),
                        true,
                    ),
                ];
                for (family, weights, finite) in families {
                    let expected = (transcription.reference)(&weights, &q8k);
                    let actual = (transcription.dot)(&weights, &q8k);
                    assert!(
                        !finite || (expected.is_finite() && actual.is_finite()),
                        "{} ({family}, seed {seed}): finite scales gave {actual:e} ({:#010x}) \
                         and {expected:e} ({:#010x}), which is not finite",
                        transcription.shader,
                        actual.to_bits(),
                        expected.to_bits()
                    );
                    assert!(
                        actual.to_bits() == expected.to_bits()
                            || (!finite && actual.is_nan() && expected.is_nan()),
                        "{} ({family}, seed {seed}): the transcription gives {actual:e} ({:#010x}), \
                         the shared order {expected:e} ({:#010x})",
                        transcription.shader,
                        actual.to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

    // ---- the tie ----

    /// Where two statement lists stop agreeing, as a sentence a person who
    /// edited a shader can act on.
    fn first_disagreement(actual: &[String], expected: &[&str]) -> Option<String> {
        for index in 0..actual.len().max(expected.len()) {
            let (reads, was) = (
                actual.get(index).map(String::as_str),
                expected.get(index).copied(),
            );
            if reads != was {
                return Some(match (reads, was) {
                    (Some(reads), Some(was)) => {
                        format!("statement {index} reads `{reads}`, not `{was}`")
                    }
                    (Some(extra), None) => format!("statement {index} is new: `{extra}`"),
                    (None, Some(gone)) => format!("statement {index}, `{gone}`, is gone"),
                    (None, None) => unreachable!("two lists end at the same index"),
                });
            }
        }
        None
    }

    /// A transcription is tied to its shader: the F32-level lines of the
    /// shader are exactly the ones the transcription was derived from.
    ///
    /// When this fails, a shader's F32 order was edited. Re-derive the
    /// transcription in this module for it and run the matrix test above:
    /// that says whether the new order is still the shared one.
    #[test]
    fn every_shader_s_float_statements_are_the_transcribed_ones() {
        for transcription in &TRANSCRIPTIONS {
            assert_eq!(
                first_disagreement(
                    &float_statements(transcription.source),
                    transcription.float_statements
                ),
                None,
                "{}: its F32 order was edited. Re-derive the transcription in \
                 src/vulkan/kquant_parity.rs and run the matrix test on it",
                transcription.shader
            );
        }
    }

    /// Scramble one accumulation order in a shader, and the tie has to go
    /// red. A comment or an integer-only edit leaves it alone.
    #[test]
    fn a_changed_f32_statement_fails_the_tie() {
        for transcription in &TRANSCRIPTIONS {
            assert!(
                !transcription.mutations.is_empty(),
                "{} has no mutations",
                transcription.shader
            );
            for mutation in transcription.mutations {
                let mut lines: Vec<String> =
                    transcription.source.lines().map(str::to_owned).collect();
                mutation.apply(&mut lines);
                let changed = float_statements(&lines.join("\n"));
                assert_ne!(
                    first_disagreement(&changed, transcription.float_statements),
                    None,
                    "{}: after {} the shader still reads as the transcribed order",
                    transcription.shader,
                    mutation.describe()
                );
            }

            let mut lines: Vec<String> = transcription.source.lines().map(str::to_owned).collect();
            lines.push("// a comment added later".to_string());
            lines.push("int unrelated = 0;".to_string());
            assert_eq!(
                first_disagreement(
                    &float_statements(&lines.join("\n")),
                    transcription.float_statements
                ),
                None,
                "{}: a comment or an integer-only line changed the F32-level statements",
                transcription.shader
            );
        }
    }

    // ---- that the pinned lines are the ones that matter ----

    /// What one super-block hands to the F32 part of a row shader.
    struct Block {
        factor: f32,
        minimum_factor: f32,
        q_min: f32,
        q8_scale: f32,
        partial: [i32; 8],
        minimum_partial: [i32; 4],
    }

    fn q4_k_blocks(weights: &[u8], q8k: &[BlockQ8K]) -> Vec<Block> {
        q8k.iter()
            .enumerate()
            .map(|(index, block)| {
                let bytes = &weights[index * BLOCK_Q4K_SIZE..];
                let h0 = word_at(bytes, 0);
                let (partial, minimum_partial) = q4_k_lane_partials(bytes, &block.qs);
                Block {
                    factor: block.d * crate::ops::f16_to_f32(h0 as u16),
                    minimum_factor: -crate::ops::f16_to_f32((h0 >> 16) as u16) * block.d,
                    q_min: crate::ops::f16_to_f32((h0 >> 16) as u16),
                    q8_scale: block.d,
                    partial,
                    minimum_partial,
                }
            })
            .collect()
    }

    fn q5_k_blocks(weights: &[u8], q8k: &[BlockQ8K]) -> Vec<Block> {
        q8k.iter()
            .enumerate()
            .map(|(index, block)| {
                let bytes = &weights[index * BLOCK_Q5K_SIZE..];
                let h0 = word_at(bytes, 0);
                let (partial, minimum_partial) = q5_k_lane_partials(bytes, &block.qs);
                Block {
                    factor: block.d * crate::ops::f16_to_f32(h0 as u16),
                    minimum_factor: -crate::ops::f16_to_f32((h0 >> 16) as u16) * block.d,
                    q_min: 0.0,
                    q8_scale: 0.0,
                    partial,
                    minimum_partial,
                }
            })
            .collect()
    }

    /// The F32 orders of Q4_K: the shared one, and the ones the mutations
    /// of the Q4_K shaders produce.
    #[derive(Clone, Copy, Debug)]
    enum Q4KOrder {
        Shared,
        MainTermFirst,
        TermsAddedTogether,
        MainTermFused,
        LanesConvertedFirst,
        MinimumReassociated,
    }

    // Each arm is a shader's statements spelled as the shader spells them.
    #[allow(clippy::assign_op_pattern)]
    fn q4_k_fold(blocks: &[Block], order: Q4KOrder) -> f32 {
        let mut block_total = 0.0f32;
        for block in blocks {
            let main_dot: i32 = block.partial.iter().sum();
            let minimum_dot: i32 = block.minimum_partial.iter().sum();
            let minimum_term = block.minimum_factor * minimum_dot as f32;
            match order {
                Q4KOrder::Shared => {
                    let main_term = block.factor * main_dot as f32;
                    block_total = block_total + minimum_term;
                    block_total = block_total + main_term;
                }
                Q4KOrder::MainTermFirst => {
                    let main_term = block.factor * main_dot as f32;
                    block_total = block_total + main_term;
                    block_total = block_total + minimum_term;
                }
                Q4KOrder::TermsAddedTogether => {
                    let main_term = block.factor * main_dot as f32;
                    block_total = block_total + (minimum_term + main_term);
                }
                Q4KOrder::MainTermFused => {
                    block_total = block_total + minimum_term;
                    block_total = block.factor.mul_add(main_dot as f32, block_total);
                }
                Q4KOrder::LanesConvertedFirst => {
                    let mut main_float = 0.0f32;
                    for lane in &block.partial {
                        main_float = main_float + *lane as f32;
                    }
                    block_total = block_total + minimum_term;
                    block_total = block_total + block.factor * main_float;
                }
                Q4KOrder::MinimumReassociated => {
                    let main_term = block.factor * main_dot as f32;
                    let reassociated = -block.q_min * (block.q8_scale * minimum_dot as f32);
                    block_total = block_total + reassociated;
                    block_total = block_total + main_term;
                }
            }
        }
        block_total
    }

    /// The F32 orders of Q5_K: the shared one, and the ones the mutations of
    /// the Q5_K shaders produce.
    #[derive(Clone, Copy, Debug)]
    enum Q5KOrder {
        Shared,
        FmaSplit,
        CorrectionFused,
        LanesAccumulatedSeparately,
        TreeMadeLinear,
    }

    fn q5_k_fold(blocks: &[Block], order: Q5KOrder) -> f32 {
        let mut sums = [0.0f32; 4];
        let mut correction = 0.0f32;
        for block in blocks {
            let minimum_dot: i32 = block.minimum_partial.iter().sum();
            for class in 0..4usize {
                let class_sum = block.partial[class] + block.partial[class + 4];
                sums[class] = match order {
                    Q5KOrder::FmaSplit => sums[class] + (class_sum as f32) * block.factor,
                    Q5KOrder::LanesAccumulatedSeparately => {
                        let low = sums[class] + (block.partial[class] as f32) * block.factor;
                        low + (block.partial[class + 4] as f32) * block.factor
                    }
                    _ => (class_sum as f32).mul_add(block.factor, sums[class]),
                };
            }
            correction = match order {
                Q5KOrder::CorrectionFused => {
                    block.minimum_factor.mul_add(minimum_dot as f32, correction)
                }
                _ => correction + block.minimum_factor * minimum_dot as f32,
            };
        }
        let s01 = sums[0] + sums[1];
        let s23 = sums[2] + sums[3];
        match order {
            Q5KOrder::TreeMadeLinear => (correction + s01) + s23,
            _ => correction + (s01 + s23),
        }
    }

    /// A Q4_K vector whose main integer sum does not fit the 24-bit
    /// significand of an F32.
    ///
    /// Every nibble is 15, every scale 63, and the activations all quantize
    /// to 127, so the block's main sum is near thirty-one million. Two
    /// nibbles are lowered -- one in lane 0 by one, one in lane 5 by two --
    /// so that the eight lane partials, each exact in F32, round once on the
    /// way up to their sum while the exact sum rounds the other way. On
    /// ordinary vectors every partial sum stays below two to the twenty-fourth
    /// and converting the lanes before the sum is invisible.
    fn saturated_q4_k() -> (Vec<u8>, Vec<BlockQ8K>) {
        let mut weights = vec![0xffu8; BLOCK_Q4K_SIZE];
        // d = 1.0, dmin = 0.0.
        weights[..4].copy_from_slice(&[0x00, 0x3c, 0x00, 0x00]);
        weights[16] = 0xef;
        weights[36] = 0xfd;
        let q8k = quantize_row_q8_k(&vec![1.0f32; 256]);
        assert!(
            q8k[0].qs.iter().all(|&value| value.abs() == 127),
            "a constant activation no longer quantizes to 127 everywhere; the saturated vector \
             needs it"
        );
        (weights, q8k)
    }

    /// The lines the tie pins are the ones that decide the bits: every order
    /// the mutations produce differs from the shared order on at least one of
    /// the vectors, so a shader edited that way would be a real divergence,
    /// not a rewording.
    ///
    /// A changed order and the shared one agree on most inputs -- they differ
    /// only where a rounding goes the other way -- so what is counted is the
    /// vectors that tell an order apart, and every order needs one.
    #[test]
    fn the_changed_orders_are_not_the_shared_order() {
        const BLOCKS: usize = 16;
        const Q4_CHANGED: [Q4KOrder; 5] = [
            Q4KOrder::MainTermFirst,
            Q4KOrder::TermsAddedTogether,
            Q4KOrder::MainTermFused,
            Q4KOrder::LanesConvertedFirst,
            Q4KOrder::MinimumReassociated,
        ];
        const Q5_CHANGED: [Q5KOrder; 4] = [
            Q5KOrder::FmaSplit,
            Q5KOrder::CorrectionFused,
            Q5KOrder::LanesAccumulatedSeparately,
            Q5KOrder::TreeMadeLinear,
        ];
        let mut q4_apart = [0usize; Q4_CHANGED.len()];
        let mut q5_apart = [0usize; Q5_CHANGED.len()];

        // Every prefix of a vector is a vector too -- a row with fewer
        // super-blocks -- and a difference can heal before the end of a long
        // one, so each prefix is compared on its own.
        let mut count_q4 = |weights: &[u8], q8k: &[BlockQ8K]| {
            for prefix in 1..=q8k.len() {
                let weights = &weights[..prefix * BLOCK_Q4K_SIZE];
                let q8k = &q8k[..prefix];
                let reference = vec_dot_q4k_q8k_i32_first(weights, q8k).to_bits();
                let blocks = q4_k_blocks(weights, q8k);
                assert_eq!(
                    q4_k_fold(&blocks, Q4KOrder::Shared).to_bits(),
                    reference,
                    "the Q4_K fold does not reproduce the row shader's arithmetic"
                );
                for (apart, order) in q4_apart.iter_mut().zip(Q4_CHANGED) {
                    *apart += usize::from(q4_k_fold(&blocks, order).to_bits() != reference);
                }
            }
        };
        let mut count_q5 = |weights: &[u8], q8k: &[BlockQ8K]| {
            for prefix in 1..=q8k.len() {
                let weights = &weights[..prefix * BLOCK_Q5K_SIZE];
                let q8k = &q8k[..prefix];
                let reference = vec_dot_q5k_q8k_i32_first(weights, q8k).to_bits();
                let blocks = q5_k_blocks(weights, q8k);
                assert_eq!(
                    q5_k_fold(&blocks, Q5KOrder::Shared).to_bits(),
                    reference,
                    "the Q5_K fold does not reproduce the row shader's arithmetic"
                );
                for (apart, order) in q5_apart.iter_mut().zip(Q5_CHANGED) {
                    *apart += usize::from(q5_k_fold(&blocks, order).to_bits() != reference);
                }
            }
        };

        // Twelve seeds, more than the matrix scans: a reassociated pair of
        // products changes a rounding in about one block in a hundred, and an
        // order needs more than one chance to show.
        for seed in 1..=12u64 {
            let input = activations(seed, 256 * BLOCKS);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            count_q4(&usable_weights(seed, BLOCK_Q4K_SIZE, BLOCKS), &q8k);
            count_q5(&usable_weights(seed + 100, BLOCK_Q5K_SIZE, BLOCKS), &q8k);
        }
        let (weights, q8k) = saturated_q4_k();
        count_q4(&weights, &q8k);

        for (apart, order) in q4_apart.iter().zip(Q4_CHANGED) {
            assert!(
                *apart > 0,
                "Q4_K: {order:?} gives the bits of the shared order on every vector, so no \
                 vector can tell that order apart"
            );
        }
        for (apart, order) in q5_apart.iter().zip(Q5_CHANGED) {
            assert!(
                *apart > 0,
                "Q5_K: {order:?} gives the bits of the shared order on every vector, so no \
                 vector can tell that order apart"
            );
        }
    }
}
