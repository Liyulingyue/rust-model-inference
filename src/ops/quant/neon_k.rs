//! ARM NEON dot-product kernels for the IQ types and for Q4_K, Q5_K and
//! Q6_K × Q8_K.

#![cfg(target_arch = "aarch64")]

use crate::ops::f16_to_f32;
use crate::ops::quant::{
    BlockQ8K, BLOCK_Q3K_SIZE, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE, KVALUES_IQ4NL,
};

/// The IQ2_XXS dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq2_xxs_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`): the same integer products and the same
/// float accumulation order, so the result matches llama.cpp bit for bit on
/// this architecture.
///
/// The super-block is 66 bytes: an f16 `d` and 64 bytes of packed indices,
/// sign indices and scales. Each sixteen-byte group covers 64 values: eight
/// of its bytes are codebook indices, each selecting eight values, four
/// more hold the sign indices, and the top nibble of two of them holds the
/// scale of a 32-value half.
///
/// The order of the float operations is the one that makes the bit-exact
/// comparison possible, and it is not the order the scalar kernel uses:
///
/// ```text
/// sumf1 += dot(group 0) * (0.5f + scale0)
/// sumf2 += dot(group 1) * (0.5f + scale1)
/// sumf  += d * (sumf1 + sumf2)
/// result  = 0.25f * sumf
/// ```
///
/// The scalar kernel accumulates the same products as integers and scales
/// once at the end (`d * bsum * 0.125`), so the two agree to a few ULP but
/// not bit for bit.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq2_xxs_q8k_neon(iq2xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let grid = &crate::ops::quant::iq_tables::IQ2XXS_GRID;
    let signs = &crate::ops::quant::iq_tables::KEVEN_SIGNS_Q2XS;
    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ2_XXS_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ2_XXS_SIZE > iq2xxs_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([
            iq2xxs_data[boff],
            iq2xxs_data[boff + 1],
        ])) * q8_block.d;
        let mut q2 = &iq2xxs_data[boff + 2..boff + 2 + 64];
        let mut q8 = q8_block.qs.as_ptr();
        let mut sumf1 = 0.0f32;
        let mut sumf2 = 0.0f32;
        // Eight 32-value groups per super-block, two at a time.
        for _ in 0..4 {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // The sixteen bytes of indices are four auxiliary words; the
            // codebook indices are their low bytes, and the sign indices and
            // the two scales come from the second and fourth word.
            let aux0 = u32::from_le_bytes([q2[0], q2[1], q2[2], q2[3]]);
            let aux1 = u32::from_le_bytes([q2[4], q2[5], q2[6], q2[7]]);
            let aux2 = u32::from_le_bytes([q2[8], q2[9], q2[10], q2[11]]);
            let aux3 = u32::from_le_bytes([q2[12], q2[13], q2[14], q2[15]]);
            q2 = &q2[16..];

            // Two eight-value codebook entries make one vector; the sign
            // table is read the same way, one eight-value entry per index.
            let grid_pair = |a: u32, b: u32| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(grid.as_ptr().add(a as usize) as *const i8),
                    vld1_s8(grid.as_ptr().add(b as usize) as *const i8),
                )
            };
            let signs_pair = |a: u32, b: u32| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(signs.as_ptr().add(a as usize * 8)),
                    vld1_s8(signs.as_ptr().add(b as usize * 8)),
                )
            };
            let byte = |word: u32, index: usize| -> u32 { (word >> (8 * index)) & 0xff };

            let q2u0 = vmulq_s8(
                grid_pair(byte(aux0, 0), byte(aux0, 1)),
                signs_pair(aux1 & 127, (aux1 >> 7) & 127),
            );
            let q2u1 = vmulq_s8(
                grid_pair(byte(aux0, 2), byte(aux0, 3)),
                signs_pair((aux1 >> 14) & 127, (aux1 >> 21) & 127),
            );
            let q2u2 = vmulq_s8(
                grid_pair(byte(aux2, 0), byte(aux2, 1)),
                signs_pair(aux3 & 127, (aux3 >> 7) & 127),
            );
            let q2u3 = vmulq_s8(
                grid_pair(byte(aux2, 2), byte(aux2, 3)),
                signs_pair((aux3 >> 14) & 127, (aux3 >> 21) & 127),
            );

            let p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q2u0, q8b0), q2u1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q2u2, q8b2), q2u3, q8b3);

            // `mul_add`, not `+= x * y`: llama.cpp is compiled with the C
            // compiler's default floating-point contraction, so the
            // multiply and the add are a single fused operation there. The
            // difference is one rounding, and one rounding is exactly what
            // a bit-exact comparison would catch.
            sumf1 = (vaddvq_s32(p1) as f32).mul_add(0.5f32 + (aux1 >> 28) as f32, sumf1);
            sumf2 = (vaddvq_s32(p2) as f32).mul_add(0.5f32 + (aux3 >> 28) as f32, sumf2);
        }
        sumf = d.mul_add(sumf1 + sumf2, sumf);
    }
    0.25f32 * sumf
}

/// The IQ2_XS dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq2_xs_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`).
///
/// The super-block is 74 bytes: an f16 `d`, 64 bytes of packed indices and
/// eight bytes of scales. Each index is a 9-bit codebook row plus a 7-bit
/// sign row; a row holds eight values, so two indices cover the sixteen
/// values of one scale group.
///
/// Unlike IQ2_XXS, the scale is per group of sixteen values and the
/// products are accumulated as integers:
///
/// ```text
/// sumi += (dot over each 16-value group) * (2*scale + 1)
/// sumf  = fma(d, sumi, sumf)
/// result = 0.125f * sumf
/// ```
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq2_xs_q8k_neon(iq2xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let grid = &crate::ops::quant::iq_tables::IQ2XS_GRID;
    let signs = &crate::ops::quant::iq_tables::KEVEN_SIGNS_Q2XS;
    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ2_XS_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ2_XS_SIZE > iq2xs_data.len() {
            break;
        }
        let d =
            f16_to_f32(u16::from_le_bytes([iq2xs_data[boff], iq2xs_data[boff + 1]])) * q8_block.d;
        let qs = &iq2xs_data[boff + 2..boff + 2 + 64];
        let sc = &iq2xs_data[boff + 66..boff + 74];

        // The eight scale bytes hold sixteen 4-bit scales: byte `k` scales
        // the two groups that start at value 16*2k and 16*(2k+1).
        let mut scales = [0i32; 16];
        for k in 0..8 {
            scales[2 * k] = 2 * (sc[k] & 0x0f) as i32 + 1;
            scales[2 * k + 1] = 2 * (sc[k] >> 4) as i32 + 1;
        }

        let mut q8 = q8_block.qs.as_ptr();
        let mut sumi = vdupq_n_s32(0);
        // Four 64-value steps per super-block.
        let mut q2 = qs;
        for ib64 in 0..4usize {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // Eight indices, each a codebook row in its low nine bits and a
            // sign row in its high seven.
            let idx = |k: usize| u16::from_le_bytes([q2[2 * k], q2[2 * k + 1]]);
            let grid_pair = |a: u16, b: u16| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(grid.as_ptr().add((a & 511) as usize) as *const i8),
                    vld1_s8(grid.as_ptr().add((b & 511) as usize) as *const i8),
                )
            };
            let signs_pair = |a: u16, b: u16| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(signs.as_ptr().add((a >> 9) as usize * 8)),
                    vld1_s8(signs.as_ptr().add((b >> 9) as usize * 8)),
                )
            };
            let q2u0 = vmulq_s8(grid_pair(idx(0), idx(1)), signs_pair(idx(0), idx(1)));
            let q2u1 = vmulq_s8(grid_pair(idx(2), idx(3)), signs_pair(idx(2), idx(3)));
            let q2u2 = vmulq_s8(grid_pair(idx(4), idx(5)), signs_pair(idx(4), idx(5)));
            let q2u3 = vmulq_s8(grid_pair(idx(6), idx(7)), signs_pair(idx(6), idx(7)));

            let p1 = vdotq_s32(vdupq_n_s32(0), q2u0, q8b0);
            let p2 = vdotq_s32(vdupq_n_s32(0), q2u1, q8b1);
            let p3 = vdotq_s32(vdupq_n_s32(0), q2u2, q8b2);
            let p4 = vdotq_s32(vdupq_n_s32(0), q2u3, q8b3);
            // The pairwise adds fold the four dots of a vector into one dot
            // per sixteen values, so every lane of `p` is one scale group.
            let p = vpaddq_s32(vpaddq_s32(p1, p2), vpaddq_s32(p3, p4));
            sumi = vmlaq_s32(sumi, p, vld1q_s32(scales.as_ptr().add(ib64 * 4)));
            // Eight u16 indices per 64-value step.
            q2 = &q2[16..];
        }
        sumf = d.mul_add(vaddvq_s32(sumi) as f32, sumf);
    }
    0.125f32 * sumf
}

/// The IQ2_S dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq2_s_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`).
///
/// The super-block is 82 bytes: an f16 `d`, 32 bytes of codebook indices,
/// 32 bytes of sign bits, eight bytes of high index bits and eight bytes
/// of scales. An index is the low eight bits of a codebook row plus two
/// bits from the high-bit plane, so the row is ten bits wide.
///
/// The sign bits are one byte per eight values, and llama.cpp spreads them
/// across the sixteen lanes of a vector with a table lookup. The spread is
/// reproduced here instruction for instruction, because the lane each sign
/// byte lands in has to match the lane of the value it belongs to.
///
/// The products are accumulated as integers and scaled per group of
/// sixteen values:
///
/// ```text
/// sumi1 += (dot over values 0..16)  * (1 + 2*scale)
/// sumi2 += (dot over values 16..32) * (1 + 2*scale)
/// sumf   = fma(d, sumi1 + sumi2, sumf)
/// result  = 0.125f * sumf
/// ```
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq2_s_q8k_neon(iq2s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    /// Selectors that spread a 32-bit sign word over the sixteen values
    /// it covers: the low half of the vector picks the word's first sign
    /// byte, the high half its second one.
    const K_MASK1: [u8; 32] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
        0x03, 0x03,
    ];
    /// One bit per value: bit `j` of the masked byte carries the sign of
    /// value `j`.
    const K_MASK2: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];

    let grid = &crate::ops::quant::iq_tables::IQ2S_GRID;
    let mask1_lo = vld1q_u8(K_MASK1.as_ptr());
    let mask1_hi = vld1q_u8(K_MASK1.as_ptr().add(16));
    let mask2 = vld1q_u8(K_MASK2.as_ptr());
    let m1 = vdupq_n_u8(1);
    let vzero = vdupq_n_s32(0);

    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ2_S_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ2_S_SIZE > iq2s_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([iq2s_data[boff], iq2s_data[boff + 1]])) * q8_block.d;
        let mut qs = &iq2s_data[boff + 2..boff + 2 + 32];
        let qh = &iq2s_data[boff + 66..boff + 66 + 8];
        let scales = &iq2s_data[boff + 74..boff + 74 + 8];
        let signs = &iq2s_data[boff + 34..boff + 34 + 32];

        let mut q8 = q8_block.qs.as_ptr();
        let mut sumi1: i32 = 0;
        let mut sumi2: i32 = 0;
        let mut sign_idx = 0usize;
        // Four steps of 64 values per super-block.
        for ib32 in (0..8).step_by(2) {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // The codebook row is the low eight bits of the index plus two
            // bits from the high-bit plane: lane `l` takes its two bits
            // from the plane byte at `ib32 + l/4`.
            let row = |l: usize| -> usize {
                let high = (qh[ib32 + l / 4] as u32) << (8 - 2 * (l % 4));
                (qs[l] as u32 | (high & 0x300)) as usize
            };
            let grid_pair = |a: usize, b: usize| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(grid.as_ptr().add(a) as *const i8),
                    vld1_s8(grid.as_ptr().add(b) as *const i8),
                )
            };
            let mut q2s0 = grid_pair(row(0), row(1));
            let mut q2s1 = grid_pair(row(2), row(3));
            let mut q2s2 = grid_pair(row(4), row(5));
            let mut q2s3 = grid_pair(row(6), row(7));
            qs = &qs[8..];

            // The four sign bytes of a 32-value group are read as two
            // 16-bit words; each word covers sixteen values. The words
            // are 16 bits wide, so word `k` starts at byte `4*k`.
            let word = |k: usize| -> u32 {
                let lo = u16::from_le_bytes([signs[sign_idx + 4 * k], signs[sign_idx + 4 * k + 1]]);
                let hi =
                    u16::from_le_bytes([signs[sign_idx + 4 * k + 2], signs[sign_idx + 4 * k + 3]]);
                lo as u32 | (hi as u32) << 16
            };
            // Spread one sign word over two vectors of sixteen lanes: the
            // low vector carries the signs of values 0..16, the high one
            // those of values 16..32.
            let spread = |w: u32| -> (uint8x16_t, uint8x16_t) {
                let v = vreinterpretq_u8_u32(vdupq_n_u32(w));
                let lo = vceqq_u8(vandq_u8(vqtbl1q_u8(v, mask1_lo), mask2), mask2);
                let hi = vceqq_u8(vandq_u8(vqtbl1q_u8(v, mask1_hi), mask2), mask2);
                (lo, hi)
            };
            let (s_lo, s_hi) = spread(word(0));
            let (t_lo, t_hi) = spread(word(1));
            sign_idx += 8;

            // A cleared sign becomes +1 and a set sign -1.
            q2s0 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(s_lo, m1)), q2s0);
            q2s1 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(s_hi, m1)), q2s1);
            q2s2 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(t_lo, m1)), q2s2);
            q2s3 = vmulq_s8(vreinterpretq_s8_u8(vorrq_u8(t_hi, m1)), q2s3);

            let p1 = vdotq_s32(vzero, q2s0, q8b0);
            let p2 = vdotq_s32(vzero, q2s1, q8b1);
            let p3 = vdotq_s32(vzero, q2s2, q8b2);
            let p4 = vdotq_s32(vzero, q2s3, q8b3);

            sumi1 += vaddvq_s32(p1) * (1 + 2 * (scales[ib32] & 0x0f) as i32);
            sumi2 += vaddvq_s32(p2) * (1 + 2 * (scales[ib32] >> 4) as i32);
            sumi1 += vaddvq_s32(p3) * (1 + 2 * (scales[ib32 + 1] & 0x0f) as i32);
            sumi2 += vaddvq_s32(p4) * (1 + 2 * (scales[ib32 + 1] >> 4) as i32);
        }
        sumf = d.mul_add((sumi1 + sumi2) as f32, sumf);
    }
    0.125f32 * sumf
}

/// The IQ3_XXS dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq3_xxs_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`): the same integer products and the same
/// float accumulation order, so the result matches llama.cpp bit for bit on
/// this architecture.
///
/// The super-block is 98 bytes: an f16 `d`, then 64 bytes of codebook
/// indices and 32 bytes of auxiliary words. The indices come first -- eight
/// of them per group of 32 values -- and every index selects a four-value
/// row of the IQ3_XXS codebook (`IQ3XXS_GRID`, four bytes per row). The
/// auxiliary words follow: one 32-bit word per group of 32 values, holding
/// a four-bit scale in its top nibble and four seven-bit sign indices in
/// its low 28 bits, one sign index per group of eight values.
///
/// The sign table is the one IQ2_XXS uses: 128 rows of eight `+1`/`-1`
/// bytes, so a signed value is the codebook value times its sign byte.
///
/// The kernel walks the super-block in four steps of 64 values. Each step
/// builds four vectors of 16 values -- the codebook row times the sign
/// bytes -- and multiplies them with the four matching vectors of the Q8_K
/// block:
///
/// ```text
/// val0 = grid(q3[0..4])   * signs(aux0 >>  0, aux0 >>  7)  // values  0..15
/// val1 = grid(q3[4..8])   * signs(aux0 >> 14, aux0 >> 21)  // values 16..31
/// val2 = grid(q3[8..12])  * signs(aux1 >>  0, aux1 >>  7)  // values 32..47
/// val3 = grid(q3[12..16]) * signs(aux1 >> 14, aux1 >> 21)  // values 48..63
/// p1 = dot(val0, q8[0..16]) + dot(val1, q8[16..32])
/// p2 = dot(val2, q8[32..48]) + dot(val3, q8[48..64])
/// ```
///
/// So `p1` covers the first 32 values of the step and `p2` the second 32,
/// each with its own auxiliary word and therefore its own scale. The dots
/// are exact integers; only the final scaling is floating point, and its
/// order is the one that makes the bit-exact comparison possible:
///
/// ```text
/// sumf1 += dot(p1) * (0.5f + scale0)
/// sumf2 += dot(p2) * (0.5f + scale1)
/// sumf  += d * (sumf1 + sumf2)
/// result  = 0.5f * sumf
/// ```
///
/// The scalar kernel instead accumulates the same products as integers,
/// scales them by `2*scale + 1` and applies the `0.25f` factor once at the
/// end, so the two agree to a few ULP but not bit for bit.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq3_xxs_q8k_neon(iq3xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let grid = &crate::ops::quant::iq_tables::IQ3XXS_GRID;
    let signs = &crate::ops::quant::iq_tables::KEVEN_SIGNS_Q2XS;
    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ3_XXS_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ3_XXS_SIZE > iq3xxs_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([
            iq3xxs_data[boff],
            iq3xxs_data[boff + 1],
        ])) * q8_block.d;
        // 64 bytes of codebook indices, then 32 bytes of auxiliary words.
        let mut q3 = &iq3xxs_data[boff + 2..boff + 2 + 64];
        let mut gas = &iq3xxs_data[boff + 2 + 64..boff + 2 + 64 + 32];
        let mut q8 = q8_block.qs.as_ptr();
        let mut sumf1 = 0.0f32;
        let mut sumf2 = 0.0f32;
        // Four 64-value steps per super-block.
        for _ in 0..4 {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // Two auxiliary words: the first scales the first 32 values of
            // the step, the second the last 32.
            let aux0 = u32::from_le_bytes([gas[0], gas[1], gas[2], gas[3]]);
            let aux1 = u32::from_le_bytes([gas[4], gas[5], gas[6], gas[7]]);
            gas = &gas[8..];

            // A codebook row is four bytes, so four rows are the four 32-bit
            // lanes of one vector -- the C's `aux32x4`, reinterpreted as the
            // bytes it really is.
            let grid_quad = |r0: u8, r1: u8, r2: u8, r3: u8| -> int8x16_t {
                let rows = [
                    grid[r0 as usize],
                    grid[r1 as usize],
                    grid[r2 as usize],
                    grid[r3 as usize],
                ];
                vreinterpretq_s8_u32(vld1q_u32(rows.as_ptr()))
            };
            // A sign row is eight bytes of `+1`/`-1`, so a sign pair is one
            // sixteen-byte vector.
            let signs_pair = |s0: u32, s1: u32| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(signs.as_ptr().add((s0 & 127) as usize * 8)),
                    vld1_s8(signs.as_ptr().add((s1 & 127) as usize * 8)),
                )
            };

            // Values 0..15 and 16..31 come from the first auxiliary word,
            // values 32..47 and 48..63 from the second one.
            let v0 = vmulq_s8(
                signs_pair(aux0 & 127, (aux0 >> 7) & 127),
                grid_quad(q3[0], q3[1], q3[2], q3[3]),
            );
            let v1 = vmulq_s8(
                signs_pair((aux0 >> 14) & 127, (aux0 >> 21) & 127),
                grid_quad(q3[4], q3[5], q3[6], q3[7]),
            );
            let v2 = vmulq_s8(
                signs_pair(aux1 & 127, (aux1 >> 7) & 127),
                grid_quad(q3[8], q3[9], q3[10], q3[11]),
            );
            let v3 = vmulq_s8(
                signs_pair((aux1 >> 14) & 127, (aux1 >> 21) & 127),
                grid_quad(q3[12], q3[13], q3[14], q3[15]),
            );
            q3 = &q3[16..];

            let p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v0, q8b0), v1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), v2, q8b2), v3, q8b3);

            // `mul_add`, not `+= x * y`: llama.cpp is compiled with the C
            // compiler's default floating-point contraction, so the
            // multiply and the add are a single fused operation there. The
            // difference is one rounding, and one rounding is exactly what
            // a bit-exact comparison would catch.
            sumf1 = (vaddvq_s32(p1) as f32).mul_add(0.5f32 + (aux0 >> 28) as f32, sumf1);
            sumf2 = (vaddvq_s32(p2) as f32).mul_add(0.5f32 + (aux1 >> 28) as f32, sumf2);
        }
        sumf = d.mul_add(sumf1 + sumf2, sumf);
    }
    0.5f32 * sumf
}

/// The IQ3_S dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq3_s_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`): the same integer products and the same
/// float accumulation order, so the result matches llama.cpp's ARM kernel
/// bit for bit on this architecture.
///
/// The super-block is 110 bytes:
///
/// ```text
/// [0:2]     d       (f16)
/// [2:66]    qs      64 codebook indices, one per group of four values
/// [66:74]   qh      eight high-bit planes, one per group of 32 values
/// [74:106]  signs   32 sign bytes, one per group of eight values
/// [106:110] scales  eight 4-bit scales, two per byte
/// ```
///
/// A value is described by three things: the codebook row it belongs to,
/// its sign and the scale of its group.
///
/// The row is the low eight bits of the index byte plus a ninth bit that
/// lives in the high-bit plane: row `j` of a 32-value group takes its
/// ninth bit from bit `j` of the plane of that group, so the row is an
/// index into the 512-entry codebook. The sign of a value is bit `t` of
/// the sign byte that covers it, and the scale of a 32-value group is
/// `1 + 2*scale`, the scale of the first group of a 64-value step being in
/// the low nibble of a scale byte and the scale of the second one in its
/// high nibble.
///
/// A codebook row is four bytes wide and holds the magnitudes of four
/// values, so a row times the signs of its four values is one vector of
/// sixteen signed bytes, and four of them are the 64 values of one step.
/// The sign bytes have to be spread over the lanes of that vector with a
/// table lookup, exactly like llama.cpp does it, because the lane each
/// sign lands in has to match the lane of the value it belongs to.
///
/// The products are accumulated as integers, one sum per 32-value group,
/// and the two sums are scaled and added to the float accumulator at the
/// end of the super-block:
///
/// ```text
/// sumi1 += (dot over the values 0..32)  * (1 + 2*scale)
/// sumi2 += (dot over the values 32..64) * (1 + 2*scale)
/// sumf   = fma(d, sumi1 + sumi2, sumf)
/// ```
///
/// The two integer sums are added first and converted to f32 once, so the
/// float work per super-block is a single multiply-add.
///
/// `mul_add`, not `+= x * y`: llama.cpp is compiled with the C compiler's
/// default floating-point contraction, so the multiply and the add are a
/// single fused operation there. The difference is one rounding, and one
/// rounding is exactly what a bit-exact comparison would catch.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq3_s_q8k_neon(iq3s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    /// Selectors that spread a sign word over the sixteen values it
    /// covers: the low half of the vector picks the word's first sign
    /// byte, the high half its second one.
    const K_MASK1: [u8; 32] = [
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03,
        0x03, 0x03,
    ];
    /// One bit per value: bit `j` of the masked byte carries the sign of
    /// value `j`.
    const K_MASK2: [u8; 16] = [
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40,
        0x80,
    ];

    let grid = &crate::ops::quant::iq_tables::IQ3S_GRID;
    let mask1_lo = vld1q_u8(K_MASK1.as_ptr());
    let mask1_hi = vld1q_u8(K_MASK1.as_ptr().add(16));
    let mask2 = vld1q_u8(K_MASK2.as_ptr());
    let m1 = vdupq_n_u8(1);
    let vzero = vdupq_n_s32(0);

    // Spread one sign word over two vectors of sixteen lanes: the low
    // vector carries the signs of the first sixteen values of the group,
    // the high one those of the last sixteen. A cleared sign becomes +1
    // and a set sign -1.
    let spread = |w: u32| -> (int8x16_t, int8x16_t) {
        let v = vreinterpretq_u8_u32(vdupq_n_u32(w));
        let lo = vceqq_u8(vandq_u8(vqtbl1q_u8(v, mask1_lo), mask2), mask2);
        let hi = vceqq_u8(vandq_u8(vqtbl1q_u8(v, mask1_hi), mask2), mask2);
        (
            vreinterpretq_s8_u8(vorrq_u8(lo, m1)),
            vreinterpretq_s8_u8(vorrq_u8(hi, m1)),
        )
    };

    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ3_S_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ3_S_SIZE > iq3s_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([iq3s_data[boff], iq3s_data[boff + 1]])) * q8_block.d;
        let mut qs = &iq3s_data[boff + 2..boff + 2 + 64];
        let qh = &iq3s_data[boff + 66..boff + 66 + 8];
        let signs = &iq3s_data[boff + 74..boff + 74 + 32];
        let sc = &iq3s_data[boff + 106..boff + 106 + 4];

        // The four scale bytes hold eight 4-bit scales: the low nibble of
        // byte `k` scales the first 32-value group of step `k`, the high
        // nibble the second one.
        let mut scales8 = [0i32; 8];
        for k in 0..4 {
            scales8[k] = 2 * (sc[k] & 0x0f) as i32 + 1;
            scales8[k + 4] = 2 * (sc[k] >> 4) as i32 + 1;
        }

        let mut q8 = q8_block.qs.as_ptr();
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut sign_off = 0usize;
        // Four steps of 64 values per super-block.
        for ib32 in (0..8usize).step_by(2) {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // The codebook row of the j-th group of four values is the low
            // eight bits of its index plus the ninth bit, which is bit `j`
            // of the high-bit plane of the 32-value group.
            let mut rows = [0usize; 16];
            for g in 0..2 {
                for j in 0..8 {
                    rows[8 * g + j] = (qs[8 * g + j] as usize)
                        | ((((qh[ib32 + g] as u16) >> j) & 1) as usize) << 8;
                }
            }
            qs = &qs[16..];

            // Four rows of four bytes make one vector of sixteen values.
            let mut words = [0u32; 4];
            for l in 0..4 {
                words[l] = grid[rows[l]];
            }
            let aux0 = vld1q_u32(words.as_ptr());
            for l in 0..4 {
                words[l] = grid[rows[4 + l]];
            }
            let aux1 = vld1q_u32(words.as_ptr());
            for l in 0..4 {
                words[l] = grid[rows[8 + l]];
            }
            let aux2 = vld1q_u32(words.as_ptr());
            for l in 0..4 {
                words[l] = grid[rows[12 + l]];
            }
            let aux3 = vld1q_u32(words.as_ptr());

            // The eight sign bytes of a 64-value step are read as four
            // 16-bit words: the first two words hold the signs of the
            // first 32 values and the last two those of the second 32.
            let s0 = u16::from_le_bytes([signs[sign_off], signs[sign_off + 1]]) as u32;
            let s1 = u16::from_le_bytes([signs[sign_off + 2], signs[sign_off + 3]]) as u32;
            let s2 = u16::from_le_bytes([signs[sign_off + 4], signs[sign_off + 5]]) as u32;
            let s3 = u16::from_le_bytes([signs[sign_off + 6], signs[sign_off + 7]]) as u32;
            sign_off += 8;
            let (sg_lo0, sg_hi0) = spread(s0 | (s1 << 16));
            let (sg_lo1, sg_hi1) = spread(s2 | (s3 << 16));

            // The magnitudes of the values with the sign of the value
            // applied to them.
            let q3s0 = vmulq_s8(sg_lo0, vreinterpretq_s8_u32(aux0));
            let q3s1 = vmulq_s8(sg_hi0, vreinterpretq_s8_u32(aux1));
            let q3s2 = vmulq_s8(sg_lo1, vreinterpretq_s8_u32(aux2));
            let q3s3 = vmulq_s8(sg_hi1, vreinterpretq_s8_u32(aux3));

            let p1 = vdotq_s32(vdotq_s32(vzero, q3s0, q8b0), q3s1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(vzero, q3s2, q8b2), q3s3, q8b3);

            // The dots are integers and the scales are small, so the
            // products stay exact.
            sumi1 = sumi1.wrapping_add(vaddvq_s32(p1) * scales8[ib32 / 2]);
            sumi2 = sumi2.wrapping_add(vaddvq_s32(p2) * scales8[ib32 / 2 + 4]);
        }
        // The two integer sums are added first and converted to f32 once,
        // and then the multiply and the add are a single fused operation,
        // like in llama.cpp.
        sumf = d.mul_add(sumi1.wrapping_add(sumi2) as f32, sumf);
    }
    sumf
}

/// The IQ1_S dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq1_s_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`): the same integer products and the same
/// float accumulation order, so the result matches llama.cpp bit for bit on
/// this architecture.
///
/// The super-block is 50 bytes: an f16 `d`, 32 bytes of codebook indices and
/// eight 16-bit "high" words. The block covers 256 values in eight groups of
/// 32. Every group owns its scale -- three bits of its high word, the
/// multiplier `2*bits + 1` -- and its delta sign, the top bit of that word.
/// Each of the group's four codebook indices is one byte of `qs` plus three
/// bits of the high word; an index selects eight values from the 2048-entry
/// grid, so one group of 32 values is four lookups.
///
/// The products are accumulated as integers, and the delta term -- the part
/// the sign bit applies to -- rides along in a third accumulator. The ARM
/// kernel walks two groups of 32 values per step: four vectors of codebook
/// values and four vectors of activations make two dot products of 32 values
/// each, and the two groups keep separate scale accumulators:
///
/// ```text
/// sumi1 += dot(group 2k)   * ls(2k)
/// sumi2 += dot(group 2k+1) * ls(2k+1)
/// sumi3 += (bsums[4k]   + bsums[4k+1]) * ls(2k)   * sign(2k)
///        + (bsums[4k+2] + bsums[4k+3]) * ls(2k+1) * sign(2k+1)
/// ```
///
/// The float accumulation order is the one that makes the bit-exact
/// comparison possible, and it is not the order the scalar kernel uses:
///
/// ```text
/// inner = fma((float)sumi3, 0.125f, (float)(sumi1 + sumi2))
/// scale = f16(d) * y.d
/// sumf  = fma(scale, inner, sumf)
/// ```
///
/// The `0.125f` is `IQ1S_DELTA`. The scalar kernel accumulates the same
/// products as integers and scales once at the end in f64, so the two agree
/// to a few ULP but not bit for bit.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq1_s_q8k_neon(iq1s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let grid = &crate::ops::quant::iq_tables::IQ1S_GRID;
    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ1_S_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ1_S_SIZE > iq1s_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([iq1s_data[boff], iq1s_data[boff + 1]]));
        let qs = &iq1s_data[boff + 2..boff + 2 + 32];
        let qh = &iq1s_data[boff + 34..boff + 34 + 16];

        let mut qs_off = 0usize;
        let mut q8 = q8_block.qs.as_ptr();
        let mut sumi1 = 0i32;
        let mut sumi2 = 0i32;
        let mut sumi3 = 0i32;
        // Eight groups of 32 values per super-block, two of them per step.
        for ib in (0..8usize).step_by(2) {
            let qh0 = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
            let qh1 = u16::from_le_bytes([qh[2 * ib + 2], qh[2 * ib + 3]]);
            // The index of a codebook row: the low byte of `qs` plus three
            // bits of the group's high word. `byte` is the offset inside the
            // eight bytes of the step, `field` the number of the three-bit
            // field inside the high word of that group.
            let idx = |byte: usize, field: usize, qh_val: u16, off: usize| -> usize {
                (qs[off + byte] as usize) | ((((qh_val >> (3 * field)) & 0x7) as usize) << 8)
            };
            // Two codebook rows make one vector; a row is eight values.
            let rows = |a: usize, b: usize| -> int8x16_t {
                vcombine_s8(
                    vld1_s8(grid.as_ptr().add(a) as *const i8),
                    vld1_s8(grid.as_ptr().add(b) as *const i8),
                )
            };

            // The first two vectors are the first group of 32 values, the
            // last two the second one.
            let q1b0 = rows(idx(0, 0, qh0, qs_off), idx(1, 1, qh0, qs_off));
            let q1b1 = rows(idx(2, 2, qh0, qs_off), idx(3, 3, qh0, qs_off));
            let q1b2 = rows(idx(4, 0, qh1, qs_off), idx(5, 1, qh1, qs_off));
            let q1b3 = rows(idx(6, 2, qh1, qs_off), idx(7, 3, qh1, qs_off));
            qs_off += 8;

            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            let p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1b0, q8b0), q1b1, q8b1);
            let p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1b2, q8b2), q1b3, q8b3);

            // The scale of a group is `2*bits + 1`, the sign of its delta is
            // the top bit of its high word.
            let ls1 = 2 * ((qh0 >> 12) & 7) as i32 + 1;
            let ls2 = 2 * ((qh1 >> 12) & 7) as i32 + 1;
            sumi1 += vaddvq_s32(p1) * ls1;
            sumi2 += vaddvq_s32(p2) * ls2;
            let sign1 = if qh0 & 0x8000 != 0 { -1 } else { 1 };
            let sign2 = if qh1 & 0x8000 != 0 { -1 } else { 1 };
            let bsums = &q8k[i].bsums;
            sumi3 += (bsums[2 * ib] as i32 + bsums[2 * ib + 1] as i32) * ls1 * sign1
                + (bsums[2 * ib + 2] as i32 + bsums[2 * ib + 3] as i32) * ls2 * sign2;
        }

        // llama.cpp: `sumf += y[i].d * f16(x[i].d) * (sumi1 + sumi2 + IQ1S_DELTA * sumi3)`.
        // The C compiler contracts the two multiplies that feed an add into
        // fused multiply-adds, and `mul_add`, not `+= x * y`, is what
        // reproduces that: one rounding less on each of the two products.
        // The `f16(d) * y.d` product stays a separate rounded multiply --
        // it is the multiplier of the outer fused operation, not its addend.
        let inner = (sumi3 as f32).mul_add(0.125f32, (sumi1 + sumi2) as f32);
        let scale = d * q8_block.d;
        sumf = scale.mul_add(inner, sumf);
    }
    sumf
}

/// The IQ1_M dot product × Q8_K, aarch64 NEON.
///
/// A transcription of llama.cpp `b96806d9`'s `ggml_vec_dot_iq1_m_q8_K`
/// (`ggml-cpu/arch/arm/quants.c`): the same integer products and the same
/// float accumulation order, so the result matches llama.cpp bit for bit on
/// this architecture.
///
/// The super-block is 56 bytes and, unlike the other IQ types, it has no
/// `d` field -- the scale is a 16-bit f16 assembled from four nibbles that
/// live in the `scales` field:
///
/// ```text
/// offset  0..32  qs       32 bytes: the low eight bits of a codebook row index
/// offset 32..48  qh       16 bytes: three more bits of that index per group of
///                            eight values, plus two sign bits per pair of groups
/// offset 48..56  scales    8 bytes: four words, each holding four 3-bit block
///                            scales in its low twelve bits and one nibble of
///                            the f16 super-scale in its high four bits
/// ```
///
/// Every group of eight values selects one row of the 2048-row IQ1_S codebook
/// (`iq1s_grid`, eight `int8` per row): the row index is the low eight bits of
/// `qs` plus three bits taken from `qh`. The codebook values are signed and
/// already carry the sign of the value, so the two sign bits of `qh` drive a
/// second, separate sum: the plain sum of the eight `q8` values, signed by the
/// group and weighted by `IQ1M_DELTA` = 0.125.
///
/// The products are grouped in blocks of 64 values -- eight groups of eight --
/// because that is what one `scales` word covers: it holds four 3-bit block
/// scales, one per group of sixteen values, each scale being `2*scale + 1`.
///
/// ```text
/// sumi1 += (dot over each 16-value group) * (2*scale + 1)
/// sumi2 += (signed sum over each 16-value group) * (2*scale + 1)
/// sumf   = fma(super_scale * d, fma(sumi2, 0.125f, sumi1), sumf)
/// ```
///
/// The scalar kernel accumulates the same products as integers in f64 and
/// scales once at the end, so the two agree to a few ULP but not bit for bit.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq1_m_q8k_neon(iq1m_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let grid = &crate::ops::quant::iq_tables::IQ1S_GRID;

    let mask = vdupq_n_s32(0x7);
    let mone = vdupq_n_s32(1);
    let mzero = vdupq_n_s32(0);

    // The four sign-delta vectors. `deltas[k]` holds the signs of the two
    // groups of eight that `qh[k]` describes: bit 3 is the sign of the first
    // group, bit 7 the sign of the second.
    let deltas = [
        vcombine_s8(vdup_n_s8(1), vdup_n_s8(1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(1)),
        vcombine_s8(vdup_n_s8(1), vdup_n_s8(-1)),
        vcombine_s8(vdup_n_s8(-1), vdup_n_s8(-1)),
    ];

    let mut sumf = 0.0f32;
    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * crate::ops::quant::BLOCK_IQ1_M_SIZE;
        if boff + crate::ops::quant::BLOCK_IQ1_M_SIZE > iq1m_data.len() {
            break;
        }
        let qs = &iq1m_data[boff..boff + 32];
        let qh = &iq1m_data[boff + 32..boff + 48];
        let sc = &iq1m_data[boff + 48..boff + 56];

        // The super-scale is four nibbles spread over the four scale words:
        // the high nibble of each word, packed back into sixteen bits.
        let sc_u16 = [
            u16::from_le_bytes([sc[0], sc[1]]),
            u16::from_le_bytes([sc[2], sc[3]]),
            u16::from_le_bytes([sc[4], sc[5]]),
            u16::from_le_bytes([sc[6], sc[7]]),
        ];
        let scale_u16 = (sc_u16[0] >> 12)
            | ((sc_u16[1] >> 8) & 0x00f0)
            | ((sc_u16[2] >> 4) & 0x0f00)
            | (sc_u16[3] & 0xf000);
        let scale_f32 = f16_to_f32(scale_u16);

        let mut sumi1 = mzero;
        let mut sumi2 = mzero;

        let mut q8 = q8_block.qs.as_ptr();
        let mut qs_off = 0usize;
        let mut qh_off = 0usize;

        // Four 64-value steps per super-block.
        for ib in (0..crate::ops::quant::QK_K / 32).step_by(2) {
            let q8b0 = vld1q_s8(q8);
            let q8b1 = vld1q_s8(q8.add(16));
            let q8b2 = vld1q_s8(q8.add(32));
            let q8b3 = vld1q_s8(q8.add(48));
            q8 = q8.add(64);

            // The codebook row of a group of eight values: the low eight bits
            // of `qs` plus three bits of `qh`, one bit group per pair of
            // groups of eight.
            let row = |l: usize| -> u16 {
                let hi = if l.is_multiple_of(2) {
                    (qh[qh_off + l / 2] as u16 & 0x07) << 8
                } else {
                    (qh[qh_off + l / 2] as u16 & 0x70) << 4
                };
                qs[qs_off + l] as u16 | hi
            };
            let load = |idx: u16| vld1_s8(grid.as_ptr().add(idx as usize) as *const i8);
            let q1b0 = vcombine_s8(load(row(0)), load(row(1)));
            let q1b1 = vcombine_s8(load(row(2)), load(row(3)));
            let q1b2 = vcombine_s8(load(row(4)), load(row(5)));
            let q1b3 = vcombine_s8(load(row(6)), load(row(7)));

            // The pairwise adds fold the four dots of a vector into one dot
            // per sixteen values, so every lane of `p` is one scale group.
            let p1 = vpaddq_s32(vdotq_s32(mzero, q1b0, q8b0), vdotq_s32(mzero, q1b1, q8b1));
            let p2 = vpaddq_s32(vdotq_s32(mzero, q1b2, q8b2), vdotq_s32(mzero, q1b3, q8b3));
            let p12 = vpaddq_s32(p1, p2);

            // The two sign bits of every `qh` byte, collected into one byte
            // per group of eight: bit 0 is the sign of the first group of the
            // pair, bit 1 the sign of the second.
            let qh32 =
                u32::from_le_bytes([qh[qh_off], qh[qh_off + 1], qh[qh_off + 2], qh[qh_off + 3]]);
            let aux32 = ((qh32 >> 3) & 0x0101_0101) | ((qh32 >> 6) & 0x0202_0202);
            let aux8 = [
                aux32 as u8,
                (aux32 >> 8) as u8,
                (aux32 >> 16) as u8,
                (aux32 >> 24) as u8,
            ];

            // The signed sums of the `q8` values, one lane per group of eight.
            let p3 = vpaddq_s32(
                vdotq_s32(mzero, deltas[aux8[0] as usize], q8b0),
                vdotq_s32(mzero, deltas[aux8[1] as usize], q8b1),
            );
            let p4 = vpaddq_s32(
                vdotq_s32(mzero, deltas[aux8[2] as usize], q8b2),
                vdotq_s32(mzero, deltas[aux8[3] as usize], q8b3),
            );
            let p34 = vpaddq_s32(p3, p4);

            // The four 3-bit block scales of this 64-value step, one per
            // group of sixteen values.
            let scw = u16::from_le_bytes([sc[2 * (ib / 2)], sc[2 * (ib / 2) + 1]]);
            let raw = [
                scw as i32,
                (scw >> 3) as i32,
                (scw >> 6) as i32,
                (scw >> 9) as i32,
            ];
            let scales_4 = vaddq_s32(
                vshlq_n_s32(vandq_s32(vld1q_s32(raw.as_ptr()), mask), 1),
                mone,
            );

            sumi1 = vmlaq_s32(sumi1, scales_4, p12);
            sumi2 = vmlaq_s32(sumi2, scales_4, p34);

            qs_off += 8;
            qh_off += 4;
        }

        // `mul_add`, not `+= x * y`: llama.cpp is compiled with the C
        // compiler's default floating-point contraction, so the multiply and
        // the add are a single fused operation there. The difference is one
        // rounding, and one rounding is exactly what a bit-exact comparison
        // would catch.
        let scaled = (vaddvq_s32(sumi2) as f32).mul_add(0.125f32, vaddvq_s32(sumi1) as f32);
        sumf = (scale_f32 * q8k[i].d).mul_add(scaled, sumf);
    }

    sumf
}

#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_iq4_nl_q8k_neon(iq4nl_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let lut = vld1q_u8(KVALUES_IQ4NL.as_ptr() as *const u8);
    let mask = vdupq_n_u8(0x0f);
    let mut total = 0.0f32;
    for (block_index, q8_block) in q8k.iter().enumerate() {
        let super_off = block_index * 8 * 18;
        if super_off + 8 * 18 > iq4nl_data.len() {
            break;
        }
        let mut super_sum = 0.0f32;
        for subblock in 0..8 {
            let off = super_off + subblock * 18;
            let d =
                f16_to_f32(u16::from_le_bytes([iq4nl_data[off], iq4nl_data[off + 1]])) * q8_block.d;
            let q4 = vld1q_u8(iq4nl_data.as_ptr().add(off + 2));
            let q8 = q8_block.qs.as_ptr().add(subblock * 32);
            let q8_low = vld1q_s8(q8 as *const i8);
            let q8_high = vld1q_s8(q8.add(16) as *const i8);
            let lo = vqtbl1q_u8(lut, vandq_u8(q4, mask));
            let hi = vqtbl1q_u8(lut, vshrq_n_u8(q4, 4));
            let dots = vdotq_s32(
                vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(lo), q8_low),
                vreinterpretq_s8_u8(hi),
                q8_high,
            );
            super_sum += d * vaddvq_s32(dots) as f32;
        }
        total += super_sum;
    }
    total
}

/// NEON dotprod kernel for Q4_K × Q8_K vec dot.
///
/// Q4_K super-block layout (144 bytes):
///   [0:2]   d (f16)
///   [2:4]   dmin (f16)
///   [4:16]  12-byte packed scales/mins (6-bit each, 8+8)
///   [16:144] 128 bytes of 4-bit nibbles (256 elements)
///
/// The nibbles are split into 4 sub-blocks of 32 bytes each.
/// Each sub-block contains 32 byte-pairs; low nibbles form the first
/// 64 values, high nibbles the next 64. The 8 per-group scales
/// apply to 8 groups of 32 values each.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_q4k_q8k_neon(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q4k_q8k_neon_impl::<false>(q4k_data, q8k)
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q4k_q8k_neon_impl<const BLOCK: bool>(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;

    let lo_mask = vdupq_n_u8(0x0F);

    let mut total = 0.0f32;

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q4K_SIZE;
        if boff + BLOCK_Q4K_SIZE > q4k_data.len() {
            break;
        }

        let d_raw = u16::from_le_bytes([q4k_data[boff], q4k_data[boff + 1]]);
        let dmin_raw = u16::from_le_bytes([q4k_data[boff + 2], q4k_data[boff + 3]]);
        let d = f16_to_f32(d_raw) * q8_block.d;
        let dmin = f16_to_f32(dmin_raw) * q8_block.d;

        // --- Unpack scales and mins via NEON bit manipulation ---
        let sc_base = boff + 4;
        let raw = vld1q_u8(q4k_data.as_ptr().add(sc_base));
        // We only use 12 bytes; the 4th u32 is padding. Extract three u32 lanes.
        let raw_u32 = vreinterpretq_u32_u8(raw);
        let u0 = vgetq_lane_u32(raw_u32, 0);
        let u1 = vgetq_lane_u32(raw_u32, 1);
        let u2 = vgetq_lane_u32(raw_u32, 2);

        let utmp3 = ((u2 >> 4) & kmask2) | (((u1 >> 6) & kmask3) << 4);
        let uaux = u1 & kmask1;
        let utmp1 = (u2 & kmask2) | (((u0 >> 6) & kmask3) << 4);
        let utmp2 = uaux;
        let utmp0 = u0 & kmask1;

        // Pack into 16 bytes: [scales(8), mins(8)]
        let packed_lo = vcreate_u64(utmp0 as u64 | ((utmp1 as u64) << 32));
        let packed_hi = vcreate_u64(utmp2 as u64 | ((utmp3 as u64) << 32));
        let packed_u8 = vcombine_u8(
            vreinterpret_u8_u64(packed_lo),
            vreinterpret_u8_u64(packed_hi),
        );
        let mins_v = vget_high_u8(packed_u8); // 8 bytes = mins
        let scales = [
            utmp0 as u8,
            (utmp0 >> 8) as u8,
            (utmp0 >> 16) as u8,
            (utmp0 >> 24) as u8,
            utmp1 as u8,
            (utmp1 >> 8) as u8,
            (utmp1 >> 16) as u8,
            (utmp1 >> 24) as u8,
        ];

        // Each min applies to two adjacent bsums (two 16-element Q8_K
        // sub-blocks), so pairwise-add the bsums before the 16-bit multiply.
        let bsums_lo = vld1q_s16(q8k[i].bsums.as_ptr());
        let bsums_hi = vld1q_s16(q8k[i].bsums.as_ptr().add(8));
        let bsums = vpaddq_s16(bsums_lo, bsums_hi);
        let mins = vreinterpretq_s16_u16(vmovl_u8(mins_v));
        let min_prod = vaddq_s32(
            vmull_s16(vget_low_s16(bsums), vget_low_s16(mins)),
            vmull_s16(vget_high_s16(bsums), vget_high_s16(mins)),
        );
        let min_sum = vaddvq_s32(min_prod);
        // The default kernel accumulates the two terms into the running total as two
        // separate operations, in this order:
        //
        //     sumf -= dmin * vaddvq_s32(prod);
        //     ...
        //     sumf += d * (sumi1 + sumi2);
        //
        // Folding them into one `total += main + min` is algebraically
        // the same but rounds differently, and a one-ULP difference in
        // the SSM branch's out projection is enough to change the
        // quantized output.
        total = if BLOCK {
            (-dmin).mul_add(min_sum as f32, total)
        } else {
            total - dmin * min_sum as f32
        };

        // --- Main dot product: 8 groups of 32 values ---
        let q4_ptr = q4k_data.as_ptr().add(boff + 16);
        let q8_ptr = q8k[i].qs.as_ptr();
        let zero = vdupq_n_s32(0);
        let mut acc_low = zero;
        let mut acc_high = zero;

        for j in 0..4 {
            let q4_lo = vld1q_u8(q4_ptr.add(j * 32));
            let q4_hi = vld1q_u8(q4_ptr.add(j * 32 + 16));

            let q4_l0 = vreinterpretq_s8_u8(vandq_u8(q4_lo, lo_mask));
            let q4_l1 = vreinterpretq_s8_u8(vandq_u8(q4_hi, lo_mask));
            let q4_h0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q4_lo));
            let q4_h1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q4_hi));

            let q8_l0 = vld1q_s8(q8_ptr.add(j * 64) as *const i8);
            let q8_l1 = vld1q_s8(q8_ptr.add(j * 64 + 16) as *const i8);
            let q8_h0 = vld1q_s8(q8_ptr.add(j * 64 + 32) as *const i8);
            let q8_h1 = vld1q_s8(q8_ptr.add(j * 64 + 48) as *const i8);

            let low_dot = vdotq_s32(vdotq_s32(zero, q4_l0, q8_l0), q4_l1, q8_l1);
            let high_dot = vdotq_s32(vdotq_s32(zero, q4_h0, q8_h0), q4_h1, q8_h1);
            acc_low = vmlaq_n_s32(acc_low, low_dot, scales[j * 2] as i32);
            acc_high = vmlaq_n_s32(acc_high, high_dot, scales[j * 2 + 1] as i32);
        }

        let main_sum = vaddvq_s32(vaddq_s32(acc_low, acc_high));
        total = if BLOCK {
            d.mul_add(main_sum as f32, total)
        } else {
            total + d * main_sum as f32
        };
    }

    total
}

#[inline(always)]
unsafe fn q3k_signed_scales_ptr(ptr: *const u8) -> [i8; 16] {
    // Callers have already checked the complete 110-byte block.
    let aux0 = u32::from_le(std::ptr::read_unaligned(ptr as *const u32));
    let aux1 = u32::from_le(std::ptr::read_unaligned(ptr.add(4) as *const u32));
    let aux2 = u32::from_le(std::ptr::read_unaligned(ptr.add(8) as *const u32));
    let words = [
        (aux0 & 0x0f0f_0f0f) | ((aux2 & 0x0303_0303) << 4),
        (aux1 & 0x0f0f_0f0f) | (((aux2 >> 2) & 0x0303_0303) << 4),
        ((aux0 >> 4) & 0x0f0f_0f0f) | (((aux2 >> 4) & 0x0303_0303) << 4),
        ((aux1 >> 4) & 0x0f0f_0f0f) | (((aux2 >> 6) & 0x0303_0303) << 4),
    ];
    let mut scales = [0i8; 16];
    for (word_index, word) in words.into_iter().enumerate() {
        let bytes = word.to_le_bytes();
        for j in 0..4 {
            scales[word_index * 4 + j] = (bytes[j] as i32 - 32) as i8;
        }
    }
    scales
}

/// Bit-for-bit NEON kernel for Q3_K × Q8_K.
///
/// The scalar kernel is the canonical Q3_K order on aarch64 (the Vulkan
/// shader and the AVX2 kernel both transcribe it), so this kernel keeps the
/// exact same integer grouping and float epilogue instead of using the
/// faster dotprod grouping.
///
/// The scalar kernel's integer part is `aux32[l] = Σ_{e ≡ l (mod 8)}
/// scale(e / 16) · q3(e) · act(e)`: the elements at `l` and `l + 8` of a
/// sixteen-element span share a lane. Here each span's two products per lane
/// are summed exactly as an i16 pair with `vmull_s8`, widened to i32,
/// multiplied by the span's signed scale and accumulated with `vmlal_n_s16`.
/// The epilogue adds `d_total · aux32[l]` sequentially for `l = 0..8` per
/// block, like the scalar loop, so the result matches it bit for bit.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vec_dot_q3k_q8k_neon(q3k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let mut sumf = 0.0f32;

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q3K_SIZE;
        if boff + BLOCK_Q3K_SIZE > q3k_data.len() {
            break;
        }

        let scales = q3k_signed_scales_ptr(q3k_data.as_ptr().add(boff + 96));

        let hmask_lo = vld1q_u8(q3k_data.as_ptr().add(boff));
        let hmask_hi = vld1q_u8(q3k_data.as_ptr().add(boff + 16));
        let qs_ptr = q3k_data.as_ptr().add(boff + 32);
        let q8_ptr = q8_block.qs.as_ptr();

        let mask3 = vdupq_n_u8(3);
        let four = vdupq_n_u8(4);
        let zero16 = vdupq_n_s16(0);
        let mut acc_lo = vdupq_n_s32(0);
        let mut acc_hi = vdupq_n_s32(0);

        for k in 0..8usize {
            let q_off = (k / 4) * 32;
            let shift = (k % 4) * 2;
            let q_lo = vld1q_u8(qs_ptr.add(q_off));
            let q_hi = vld1q_u8(qs_ptr.add(q_off + 16));
            let (ql_lo, ql_hi) = match shift {
                0 => (vandq_u8(q_lo, mask3), vandq_u8(q_hi, mask3)),
                2 => (
                    vandq_u8(vshrq_n_u8::<2>(q_lo), mask3),
                    vandq_u8(vshrq_n_u8::<2>(q_hi), mask3),
                ),
                4 => (
                    vandq_u8(vshrq_n_u8::<4>(q_lo), mask3),
                    vandq_u8(vshrq_n_u8::<4>(q_hi), mask3),
                ),
                _ => (
                    vandq_u8(vshrq_n_u8::<6>(q_lo), mask3),
                    vandq_u8(vshrq_n_u8::<6>(q_hi), mask3),
                ),
            };
            let bit = vdupq_n_u8(1u8 << k);
            let high_lo = vtstq_u8(hmask_lo, bit);
            let high_hi = vtstq_u8(hmask_hi, bit);
            let q3_lo = vsubq_s8(
                vreinterpretq_s8_u8(ql_lo),
                vreinterpretq_s8_u8(vbicq_u8(four, high_lo)),
            );
            let q3_hi = vsubq_s8(
                vreinterpretq_s8_u8(ql_hi),
                vreinterpretq_s8_u8(vbicq_u8(four, high_hi)),
            );
            let act_lo = vld1q_s8(q8_ptr.add(k * 32) as *const i8);
            let act_hi = vld1q_s8(q8_ptr.add(k * 32 + 16) as *const i8);

            // Span 2k: elements 0..16 of this plane.
            let pair_lo = vmlal_s8(
                vmlal_s8(zero16, vget_low_s8(q3_lo), vget_low_s8(act_lo)),
                vget_high_s8(q3_lo),
                vget_high_s8(act_lo),
            );
            let scale_lo = scales[2 * k] as i16;
            acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(pair_lo), scale_lo);
            acc_hi = vmlal_high_n_s16(acc_hi, pair_lo, scale_lo);

            // Span 2k + 1: elements 16..32 of this plane.
            let pair_hi = vmlal_s8(
                vmlal_s8(zero16, vget_low_s8(q3_hi), vget_low_s8(act_hi)),
                vget_high_s8(q3_hi),
                vget_high_s8(act_hi),
            );
            let scale_hi = scales[2 * k + 1] as i16;
            acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(pair_hi), scale_hi);
            acc_hi = vmlal_high_n_s16(acc_hi, pair_hi, scale_hi);
        }

        let d = f16_to_f32(u16::from_le(std::ptr::read_unaligned(
            q3k_data.as_ptr().add(boff + 108) as *const u16,
        )));
        let d_total = d * q8_block.d;
        let f_lo = vcvtq_f32_s32(acc_lo);
        let f_hi = vcvtq_f32_s32(acc_hi);
        sumf += d_total * vgetq_lane_f32::<0>(f_lo);
        sumf += d_total * vgetq_lane_f32::<1>(f_lo);
        sumf += d_total * vgetq_lane_f32::<2>(f_lo);
        sumf += d_total * vgetq_lane_f32::<3>(f_lo);
        sumf += d_total * vgetq_lane_f32::<0>(f_hi);
        sumf += d_total * vgetq_lane_f32::<1>(f_hi);
        sumf += d_total * vgetq_lane_f32::<2>(f_hi);
        sumf += d_total * vgetq_lane_f32::<3>(f_hi);
    }

    sumf
}

/// NEON dotprod kernel for Q3_K × Q8_K.
///
/// Each 16-element group is reduced with `vdotq_s32` and its signed scale is
/// applied as an integer before the block's single float scale. This is the
/// grouping used by llama.cpp's ARM kernel and is materially faster than the
/// bit-exact form above on Apple Silicon. It is opt-in through
/// `RMI_Q3K_NEON_DOTPROD=1`; the default stays on the bit-exact form so
/// existing Q3_K models do not silently change output. The integer sum is
/// exact; only the final float grouping differs from the scalar kernel, which
/// is within the lossy-quantization contract.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q3k_lane_low0<const HIGH_SHIFT: i32>(
    q3bits: std::arch::aarch64::uint8x16_t,
    qh: std::arch::aarch64::uint8x16_t,
    mask: std::arch::aarch64::uint8x16_t,
    q8: std::arch::aarch64::int8x16_t,
    mask3: std::arch::aarch64::uint8x16_t,
    zero: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    let q3 = vsubq_s8(
        vreinterpretq_s8_u8(vandq_u8(q3bits, mask3)),
        vreinterpretq_s8_u8(vshlq_n_u8::<HIGH_SHIFT>(vbicq_u8(mask, qh))),
    );
    vdotq_s32(zero, q3, q8)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q3k_lane_low<const SHIFT: i32, const HIGH_SHIFT: i32>(
    q3bits: std::arch::aarch64::uint8x16_t,
    qh: std::arch::aarch64::uint8x16_t,
    mask: std::arch::aarch64::uint8x16_t,
    q8: std::arch::aarch64::int8x16_t,
    mask3: std::arch::aarch64::uint8x16_t,
    zero: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    let q3 = vsubq_s8(
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<SHIFT>(q3bits), mask3)),
        vreinterpretq_s8_u8(vshlq_n_u8::<HIGH_SHIFT>(vbicq_u8(mask, qh))),
    );
    vdotq_s32(zero, q3, q8)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q3k_lane_high0<const SHIFT: i32>(
    q3bits: std::arch::aarch64::uint8x16_t,
    qh: std::arch::aarch64::uint8x16_t,
    mask: std::arch::aarch64::uint8x16_t,
    q8: std::arch::aarch64::int8x16_t,
    mask3: std::arch::aarch64::uint8x16_t,
    zero: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    let q3 = vsubq_s8(
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<SHIFT>(q3bits), mask3)),
        vreinterpretq_s8_u8(vbicq_u8(mask, qh)),
    );
    vdotq_s32(zero, q3, q8)
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q3k_lane_high<const SHIFT: i32, const HIGH_SHIFT: i32>(
    q3bits: std::arch::aarch64::uint8x16_t,
    qh: std::arch::aarch64::uint8x16_t,
    mask: std::arch::aarch64::uint8x16_t,
    q8: std::arch::aarch64::int8x16_t,
    mask3: std::arch::aarch64::uint8x16_t,
    zero: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    let high = vshrq_n_u8::<HIGH_SHIFT>(vbicq_u8(mask, qh));
    let q3 = vsubq_s8(
        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<SHIFT>(q3bits), mask3)),
        vreinterpretq_s8_u8(high),
    );
    vdotq_s32(zero, q3, q8)
}

#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_q3k_q8k_neon_dotprod(q3k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let mask3 = vdupq_n_u8(0x03);
    let m0 = vdupq_n_u8(0x01);
    let m1 = vdupq_n_u8(0x02);
    let m2 = vdupq_n_u8(0x04);
    let m3 = vdupq_n_u8(0x08);
    let zero = vdupq_n_s32(0);
    let mut sum = 0.0f32;

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q3K_SIZE;
        if boff + BLOCK_Q3K_SIZE > q3k_data.len() {
            break;
        }

        let scales = q3k_signed_scales_ptr(q3k_data.as_ptr().add(boff + 96));
        let mut qh_lo = vld1q_u8(q3k_data.as_ptr().add(boff));
        let mut qh_hi = vld1q_u8(q3k_data.as_ptr().add(boff + 16));
        let q3 = q3k_data.as_ptr().add(boff + 32);
        let q8 = q8_block.qs.as_ptr() as *const i8;
        let mut acc = zero;

        for group in 0..2usize {
            let q3_lo = vld1q_u8(q3.add(group * 32));
            let q3_hi = vld1q_u8(q3.add(group * 32 + 16));
            let q8_base = group * 128;
            let s = &scales[group * 8..group * 8 + 8];
            let q8_0 = vld1q_s8(q8.add(q8_base));
            let q8_1 = vld1q_s8(q8.add(q8_base + 16));
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_low0::<2>(q3_lo, qh_lo, m0, q8_0, mask3, zero),
                s[0] as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_low0::<2>(q3_hi, qh_hi, m0, q8_1, mask3, zero),
                s[1] as i32,
            );
            let q8_2 = vld1q_s8(q8.add(q8_base + 32));
            let q8_3 = vld1q_s8(q8.add(q8_base + 48));
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_low::<2, 1>(q3_lo, qh_lo, m1, q8_2, mask3, zero),
                s[2] as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_low::<2, 1>(q3_hi, qh_hi, m1, q8_3, mask3, zero),
                s[3] as i32,
            );
            let q8_4 = vld1q_s8(q8.add(q8_base + 64));
            let q8_5 = vld1q_s8(q8.add(q8_base + 80));
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_high0::<4>(q3_lo, qh_lo, m2, q8_4, mask3, zero),
                s[4] as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_high0::<4>(q3_hi, qh_hi, m2, q8_5, mask3, zero),
                s[5] as i32,
            );
            let q8_6 = vld1q_s8(q8.add(q8_base + 96));
            let q8_7 = vld1q_s8(q8.add(q8_base + 112));
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_high::<6, 1>(q3_lo, qh_lo, m3, q8_6, mask3, zero),
                s[6] as i32,
            );
            acc = vmlaq_n_s32(
                acc,
                q3k_lane_high::<6, 1>(q3_hi, qh_hi, m3, q8_7, mask3, zero),
                s[7] as i32,
            );

            if group == 0 {
                qh_lo = vshrq_n_u8::<4>(qh_lo);
                qh_hi = vshrq_n_u8::<4>(qh_hi);
            }
        }

        let d = f16_to_f32(u16::from_le(std::ptr::read_unaligned(
            q3k_data.as_ptr().add(boff + 108) as *const u16,
        )));
        sum += d * q8_block.d * vaddvq_s32(acc) as f32;
    }

    sum
}

/// The dot product of one 32-element Q5_K group.
///
/// The group index is a const generic so the high-bit extraction compiles to
/// an immediate shift, and so the even/odd nibble choice folds away.
#[inline]
#[target_feature(enable = "neon,dotprod")]
unsafe fn q5_group_dot<const G: i32>(
    qh: *const u8,
    chunk: *const u8,
    act: *const i8,
    nibble_mask: std::arch::aarch64::uint8x16_t,
    zero32: std::arch::aarch64::int32x4_t,
) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;

    let nib0 = vld1q_u8(chunk);
    let nib1 = vld1q_u8(chunk.add(16));
    let (nib0, nib1) = if G & 1 == 0 {
        (vandq_u8(nib0, nibble_mask), vandq_u8(nib1, nibble_mask))
    } else {
        (vshrq_n_u8::<4>(nib0), vshrq_n_u8::<4>(nib1))
    };
    // The high bit of the group lives in bit `G` of qh. Comparing against a
    // broadcast mask keeps the extraction to a constant number of
    // instructions: the immediate-shift form cannot express a shift of zero.
    let bit = vdupq_n_u8(1u8 << G);
    let high0 = vceqq_u8(vandq_u8(vld1q_u8(qh), bit), bit);
    let high1 = vceqq_u8(vandq_u8(vld1q_u8(qh.add(16)), bit), bit);
    let weight0 = vorrq_u8(nib0, vandq_u8(high0, vdupq_n_u8(0x10)));
    let weight1 = vorrq_u8(nib1, vandq_u8(high1, vdupq_n_u8(0x10)));
    let act0 = vld1q_s8(act.add(G as usize * 32));
    let act1 = vld1q_s8(act.add(G as usize * 32 + 16));
    let dot0 = vdotq_s32(zero32, vreinterpretq_s8_u8(weight0), act0);
    let dot1 = vdotq_s32(zero32, vreinterpretq_s8_u8(weight1), act1);
    vaddq_s32(dot0, dot1)
}

/// ARM NEON dot-product kernel for Q5_K × Q8_K.
///
/// The scalar reference expands a block into 256 bytes and then walks them
/// one at a time, so every element costs a branch, a nibble split and a
/// multiply. This kernel keeps the block packed and dequantizes one
/// 32-element group at a time: the packed nibbles of groups 2c and 2c+1
/// share one 32-byte chunk, and the high bits are one 32-byte read.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_q5k_q8k_neon(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q5k_q8k_neon_impl::<false>(q5k_data, q8k)
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q5k_q8k_neon_impl<const BLOCK: bool>(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nibble_mask = vdupq_n_u8(0x0F);
    let zero32 = vdupq_n_s32(0);

    // Four accumulators, one per position class inside a 32-element group.
    // Two integer accumulators keep the eight groups off one dependency
    // chain.
    let mut sums = vdupq_n_f32(0.0);
    let mut correction = 0.0f32;

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q5K_SIZE;
        if boff + BLOCK_Q5K_SIZE > q5k_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([q5k_data[boff], q5k_data[boff + 1]])) * q8_block.d;
        let dmin =
            -f16_to_f32(u16::from_le_bytes([q5k_data[boff + 2], q5k_data[boff + 3]])) * q8_block.d;

        // Eight scales and eight minimums, six bits each, packed in 12 bytes.
        // Each minimum covers the 32 activations of its group.
        let packed = &q5k_data[boff + 4..boff + 16];
        let mut scales = [0i32; 8];
        let mut mins = [0u8; 8];
        for j in 0..8 {
            if j < 4 {
                scales[j] = i32::from(packed[j] & 63);
                mins[j] = packed[j + 4] & 63;
            } else {
                scales[j] = i32::from((packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4));
                mins[j] = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
            }
        }

        let qh = q5k_data.as_ptr().add(boff + 16);
        let qs = q5k_data.as_ptr().add(boff + 48);
        let act = q8k[i].qs.as_ptr();
        let mut acc_even = zero32;
        let mut acc_odd = zero32;
        // Group `g` reads the packed nibbles of chunk `g / 2`, the low nibble
        // when `g` is even, and the high bit of qh at bit `g`.
        let chunk0 = qs;
        let chunk1 = qs.add(32);
        let chunk2 = qs.add(64);
        let chunk3 = qs.add(96);
        acc_even = vmlaq_n_s32(
            acc_even,
            q5_group_dot::<0>(qh, chunk0, act, nibble_mask, zero32),
            scales[0],
        );
        acc_odd = vmlaq_n_s32(
            acc_odd,
            q5_group_dot::<1>(qh, chunk0, act, nibble_mask, zero32),
            scales[1],
        );
        acc_even = vmlaq_n_s32(
            acc_even,
            q5_group_dot::<2>(qh, chunk1, act, nibble_mask, zero32),
            scales[2],
        );
        acc_odd = vmlaq_n_s32(
            acc_odd,
            q5_group_dot::<3>(qh, chunk1, act, nibble_mask, zero32),
            scales[3],
        );
        acc_even = vmlaq_n_s32(
            acc_even,
            q5_group_dot::<4>(qh, chunk2, act, nibble_mask, zero32),
            scales[4],
        );
        acc_odd = vmlaq_n_s32(
            acc_odd,
            q5_group_dot::<5>(qh, chunk2, act, nibble_mask, zero32),
            scales[5],
        );
        acc_even = vmlaq_n_s32(
            acc_even,
            q5_group_dot::<6>(qh, chunk3, act, nibble_mask, zero32),
            scales[6],
        );
        acc_odd = vmlaq_n_s32(
            acc_odd,
            q5_group_dot::<7>(qh, chunk3, act, nibble_mask, zero32),
            scales[7],
        );
        let lanes = vaddq_s32(acc_even, acc_odd);
        if !BLOCK {
            sums = vfmaq_n_f32(sums, vcvtq_f32_s32(lanes), d);
        }

        // The minimum correction: the Q8_K block carries the activation sums
        // of its 16 half-groups, and each minimum covers two of them.
        let mins_wide = vmovl_u8(vld1_u8(mins.as_ptr()));
        let mins_lo = vreinterpretq_s16_u16(vzip1q_u16(mins_wide, mins_wide));
        let mins_hi = vreinterpretq_s16_u16(vzip2q_u16(mins_wide, mins_wide));
        let bsums_lo = vld1q_s16(q8k[i].bsums.as_ptr());
        let bsums_hi = vld1q_s16(q8k[i].bsums.as_ptr().add(8));
        let prod0 = vmlal_s16(zero32, vget_low_s16(mins_lo), vget_low_s16(bsums_lo));
        let prod1 = vmlal_s16(zero32, vget_high_s16(mins_lo), vget_high_s16(bsums_lo));
        let prod2 = vmlal_s16(zero32, vget_low_s16(mins_hi), vget_low_s16(bsums_hi));
        let prod3 = vmlal_s16(zero32, vget_high_s16(mins_hi), vget_high_s16(bsums_hi));
        let sumi = vaddvq_s32(vaddq_s32(prod0, prod1)) + vaddvq_s32(vaddq_s32(prod2, prod3));
        let minimum = dmin * sumi as f32;
        correction += if BLOCK {
            d.mul_add(vaddvq_s32(lanes) as f32, minimum)
        } else {
            minimum
        };
    }

    correction + vaddvq_f32(sums)
}

/// The weights of one 32-element Q6_K group, as two signed byte vectors.
///
/// Group `G` takes the low or the high nibble of one 64-byte `ql` chunk and
/// two bits of the 32-byte `qh` chunk. The two bits are the field at bit
/// `2 * G` of every `qh` byte, and the value is the six-bit code minus 32.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q6_group_weights<const G: usize>(
    ql: *const u8,
    qh: *const u8,
    nibble_mask: std::arch::aarch64::uint8x16_t,
    high_mask: std::arch::aarch64::uint8x16_t,
    shift: std::arch::aarch64::uint8x16_t,
) -> (std::arch::aarch64::int8x16_t, std::arch::aarch64::int8x16_t) {
    use std::arch::aarch64::*;

    let ql_offset = if G == 1 || G == 3 { 32 } else { 0 };
    let high_nibble = G == 2 || G == 3;
    let ql0 = vld1q_u8(ql.add(ql_offset));
    let ql1 = vld1q_u8(ql.add(ql_offset + 16));
    let qh0 = vld1q_u8(qh);
    let qh1 = vld1q_u8(qh.add(16));
    let (nib0, nib1) = if high_nibble {
        (vshrq_n_u8::<4>(ql0), vshrq_n_u8::<4>(ql1))
    } else {
        (vandq_u8(ql0, nibble_mask), vandq_u8(ql1, nibble_mask))
    };
    // A negative shift amount turns the variable left shift into a right
    // shift, and the immediate-shift form cannot express a shift of zero.
    let back = vnegq_s8(vreinterpretq_s8_u8(shift));
    let high0 = vshlq_n_u8(vandq_u8(vshlq_u8(qh0, back), high_mask), 4);
    let high1 = vshlq_n_u8(vandq_u8(vshlq_u8(qh1, back), high_mask), 4);
    // The unsigned subtraction wraps into the signed six-bit range.
    (
        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib0, high0), vdupq_n_u8(32))),
        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib1, high1), vdupq_n_u8(32))),
    )
}

/// Adds one scaled 16-element half-group into the eight integer lanes.
///
/// Lane `l` takes the products of elements `l` and `l + 8`. That is the
/// pairing the scalar reference uses, and Q6_K is compared bit for bit, so
/// the integer grouping has to match even though any regrouping would give
/// the same real sum.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn q6_half_group(
    weight: std::arch::aarch64::int8x16_t,
    act: std::arch::aarch64::int8x16_t,
    scale: i32,
    acc_lo: std::arch::aarch64::int32x4_t,
    acc_hi: std::arch::aarch64::int32x4_t,
) -> (std::arch::aarch64::int32x4_t, std::arch::aarch64::int32x4_t) {
    use std::arch::aarch64::*;

    let mut prod = vmlal_s8(vdupq_n_s16(0), vget_low_s8(weight), vget_low_s8(act));
    prod = vmlal_high_s8(prod, weight, act);
    (
        vmlal_n_s16(acc_lo, vget_low_s16(prod), scale as i16),
        vmlal_high_n_s16(acc_hi, prod, scale as i16),
    )
}

/// Bit-for-bit NEON kernel for Q6_K × Q8_K.
///
/// Reproduces the scalar reference reduction exactly: the `{l, l + 8}` lane
/// pairing, the per-block `d * aux` rounding, and the sequential eight-lane
/// final sum. Slower than the dotprod path, but the only version that the
/// Vulkan self-check can compare against with zero tolerance. Used in tests
/// and as a verification reference; production calls
/// [`vec_dot_q6k_q8k_neon`], which is mathematically equivalent but
/// reorganizes the integer grouping for dotprod throughput.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn vec_dot_q6k_q8k_neon_bits(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nibble_mask = vdupq_n_u8(0x0F);
    let high_mask = vdupq_n_u8(0x03);

    // Eight integer lanes split across two vectors; the last four live in
    // `sums_hi` so the final sum can be walked in lane order.
    let mut sums_lo = vdupq_n_f32(0.0);
    let mut sums_hi = vdupq_n_f32(0.0);

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q6K_SIZE;
        if boff + BLOCK_Q6K_SIZE > q6k_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([
            q6k_data[boff + 208],
            q6k_data[boff + 209],
        ])) * q8_block.d;
        // One signed scale per 16 elements.
        let scales = &q6k_data[boff + 192..boff + 208];
        let ql = q6k_data.as_ptr().add(boff);
        let qh = q6k_data.as_ptr().add(boff + 128);
        let act = q8k[i].qs.as_ptr();

        let mut acc_lo = vdupq_n_s32(0);
        let mut acc_hi = vdupq_n_s32(0);
        for chunk in 0..2usize {
            let ql_chunk = ql.add(chunk * 64);
            let qh_chunk = qh.add(chunk * 32);
            let act_chunk = act.add(chunk * 128);
            let base = chunk * 8;
            macro_rules! group {
                ($g:literal, $shift:literal) => {{
                    let (low, high) = q6_group_weights::<$g>(
                        ql_chunk,
                        qh_chunk,
                        nibble_mask,
                        high_mask,
                        vdupq_n_u8($shift),
                    );
                    let group_act = act_chunk.add($g * 32);
                    (acc_lo, acc_hi) = q6_half_group(
                        low,
                        vld1q_s8(group_act),
                        i32::from(scales[base + $g * 2] as i8),
                        acc_lo,
                        acc_hi,
                    );
                    (acc_lo, acc_hi) = q6_half_group(
                        high,
                        vld1q_s8(group_act.add(16)),
                        i32::from(scales[base + $g * 2 + 1] as i8),
                        acc_lo,
                        acc_hi,
                    );
                }};
            }
            group!(0, 0);
            group!(1, 2);
            group!(2, 4);
            group!(3, 6);
        }
        // The scalar reference multiplies by `d` and adds per lane; keep the
        // two roundings separate instead of fusing them into an FMA.
        sums_lo = vaddq_f32(sums_lo, vmulq_n_f32(vcvtq_f32_s32(acc_lo), d));
        sums_hi = vaddq_f32(sums_hi, vmulq_n_f32(vcvtq_f32_s32(acc_hi), d));
    }

    // Sequential, lane 0 through lane 7, like `for l in 0..8 { sumf += sums[l] }`.
    let lanes = [
        vgetq_lane_f32::<0>(sums_lo),
        vgetq_lane_f32::<1>(sums_lo),
        vgetq_lane_f32::<2>(sums_lo),
        vgetq_lane_f32::<3>(sums_lo),
        vgetq_lane_f32::<0>(sums_hi),
        vgetq_lane_f32::<1>(sums_hi),
        vgetq_lane_f32::<2>(sums_hi),
        vgetq_lane_f32::<3>(sums_hi),
    ];
    let mut sumf = 0.0f32;
    for lane in lanes {
        sumf += lane;
    }
    sumf
}

/// Fast NEON dotprod kernel for Q6_K × Q8_K.
///
/// The default specialization uses the canonical Q6_K order (transcribed as
/// [`crate::ops::quant::kquant_i32_first::vec_dot_q6k_q8k_i32_first`]):
/// four f32 lanes with consecutive-element ownership, one fused
/// multiply-add per block, and a `(s0+s1)+(s2+s3)` final reduction. It runs
/// ~40 % faster than [`vec_dot_q6k_q8k_neon_bits`] (32 vs 23 GINTOP/s on
/// the aarch64 box); that kernel stays as the scalar-order fallback for
/// hosts without dotprod. The Vulkan shader transcribes this order, so the
/// GPU agrees with this kernel bit for bit.
#[target_feature(enable = "neon,dotprod")]
pub(crate) unsafe fn vec_dot_q6k_q8k_neon(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q6k_q8k_neon_impl::<false>(q6k_data, q8k)
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn vec_dot_q6k_q8k_neon_impl<const BLOCK: bool>(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::aarch64::*;

    let nibble_mask = vdupq_n_u8(0x0F);
    let high_mask = vdupq_n_u8(0x03);
    let zero32 = vdupq_n_s32(0);

    let mut sums = vdupq_n_f32(0.0);
    let mut total = 0.0;

    for (i, q8_block) in q8k.iter().enumerate() {
        let boff = i * BLOCK_Q6K_SIZE;
        if boff + BLOCK_Q6K_SIZE > q6k_data.len() {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([
            q6k_data[boff + 208],
            q6k_data[boff + 209],
        ])) * q8_block.d;
        let scales = &q6k_data[boff + 192..boff + 208];
        let ql = q6k_data.as_ptr().add(boff);
        let qh = q6k_data.as_ptr().add(boff + 128);
        let act = q8k[i].qs.as_ptr();

        let mut acc_even = zero32;
        let mut acc_odd = zero32;
        for chunk in 0..2usize {
            let ql_chunk = ql.add(chunk * 64);
            let qh_chunk = qh.add(chunk * 32);
            let act_chunk = act.add(chunk * 128);
            let base = chunk * 8;

            macro_rules! group {
                ($g:literal, $shift:literal) => {{
                    let ql_offset = if $g == 1 || $g == 3 { 32 } else { 0 };
                    let high_nibble = $g == 2 || $g == 3;
                    let ql0 = vld1q_u8(ql_chunk.add(ql_offset));
                    let ql1 = vld1q_u8(ql_chunk.add(ql_offset + 16));
                    let qh0 = vld1q_u8(qh_chunk);
                    let qh1 = vld1q_u8(qh_chunk.add(16));
                    let (nib0, nib1) = if high_nibble {
                        (vshrq_n_u8::<4>(ql0), vshrq_n_u8::<4>(ql1))
                    } else {
                        (vandq_u8(ql0, nibble_mask), vandq_u8(ql1, nibble_mask))
                    };
                    let back = vnegq_s8(vreinterpretq_s8_u8(vdupq_n_u8($shift)));
                    let high0 = vshlq_n_u8(vandq_u8(vshlq_u8(qh0, back), high_mask), 4);
                    let high1 = vshlq_n_u8(vandq_u8(vshlq_u8(qh1, back), high_mask), 4);
                    let weight0 =
                        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib0, high0), vdupq_n_u8(32)));
                    let weight1 =
                        vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib1, high1), vdupq_n_u8(32)));
                    let dot0 = vdotq_s32(zero32, weight0, vld1q_s8(act_chunk.add($g * 32)));
                    let dot1 = vdotq_s32(zero32, weight1, vld1q_s8(act_chunk.add($g * 32 + 16)));
                    if $g % 2 == 0 {
                        acc_even = vaddq_s32(
                            acc_even,
                            vaddq_s32(
                                vmulq_n_s32(dot0, i32::from(scales[base + $g * 2] as i8)),
                                vmulq_n_s32(dot1, i32::from(scales[base + $g * 2 + 1] as i8)),
                            ),
                        );
                    } else {
                        acc_odd = vaddq_s32(
                            acc_odd,
                            vaddq_s32(
                                vmulq_n_s32(dot0, i32::from(scales[base + $g * 2] as i8)),
                                vmulq_n_s32(dot1, i32::from(scales[base + $g * 2 + 1] as i8)),
                            ),
                        );
                    }
                }};
            }
            group!(0, 0);
            group!(1, 2);
            group!(2, 4);
            group!(3, 6);
        }
        let lanes = vaddq_s32(acc_even, acc_odd);
        if BLOCK {
            total = d.mul_add(vaddvq_s32(lanes) as f32, total);
        } else {
            sums = vfmaq_n_f32(sums, vcvtq_f32_s32(lanes), d);
        }
    }

    if BLOCK {
        total
    } else {
        vaddvq_f32(sums)
    }
}

/// Finish the integer dot before scaling each K block. Small differences
/// between lane sums can otherwise flip the next Q8_K activation scale.
pub(crate) fn block_projection(
    weight: &crate::ops::kernel::Weight<'_>,
    input: &[BlockQ8K],
    output: &mut [f32],
    first: usize,
) -> bool {
    use crate::core::tensor::GGMLType;
    if !crate::ops::has_neon() || !std::arch::is_aarch64_feature_detected!("dotprod") {
        return false;
    }
    let (size, dot): (usize, unsafe fn(&[u8], &[BlockQ8K]) -> f32) = match weight.ggml_type {
        GGMLType::Q4K => (BLOCK_Q4K_SIZE, vec_dot_q4k_q8k_neon_impl::<true>),
        GGMLType::Q5K => (BLOCK_Q5K_SIZE, vec_dot_q5k_q8k_neon_impl::<true>),
        GGMLType::Q6K => (BLOCK_Q6K_SIZE, vec_dot_q6k_q8k_neon_impl::<true>),
        _ => return false,
    };
    let Some(bytes) = weight.kernel.weight_bytes() else {
        return false;
    };
    let Some(stride) = input.len().checked_mul(size) else {
        return false;
    };
    if stride == 0
        || bytes.len() / stride < weight.n_out
        || first > weight.n_out
        || output.len() > weight.n_out - first
    {
        return false;
    }
    for (out, row) in output
        .iter_mut()
        .zip(bytes[first * stride..].chunks_exact(stride))
    {
        // SAFETY: checked full rows and dotprod above.
        *out = unsafe { dot(row, input) };
    }
    true
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::ops::quant::{
        vec_dot_q3k_q8k, vec_dot_q3k_q8k_scalar, vec_dot_q4k_q8k_scalar, vec_dot_q5k_q8k_scalar,
        vec_dot_q6k_q8k, vec_dot_q6k_q8k_scalar, BlockQ8K, BLOCK_Q3K_SIZE, BLOCK_Q4K_SIZE,
        BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE,
    };

    #[test]
    fn q3k_neon_matches_scalar_bits() {
        let mut bytes = Vec::new();
        let mut activations = Vec::new();
        for seed in 0..9usize {
            let mut block = vec![0u8; BLOCK_Q3K_SIZE];
            for (index, value) in block[..108].iter_mut().enumerate() {
                *value = (index * 131 + seed * 53) as u8;
            }
            block[108..110]
                .copy_from_slice(&crate::ops::f32_to_f16(0.125 + seed as f32 * 0.25).to_le_bytes());
            bytes.extend(block);
            let qs = std::array::from_fn(|index| (index * 193 + seed * 29) as u8 as i8);
            let bsums = std::array::from_fn(|group| {
                qs[group * 16..group * 16 + 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum()
            });
            activations.push(BlockQ8K {
                d: 0.03125,
                qs,
                bsums,
            });
        }
        for blocks in [0usize, 1, 2, 9] {
            let input = &activations[..blocks];
            let weights = &bytes[..blocks * BLOCK_Q3K_SIZE];
            let expected = vec_dot_q3k_q8k_scalar(weights, input);
            let actual = unsafe { vec_dot_q3k_q8k_neon(weights, input) };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "blocks={blocks}: neon={actual:e} scalar={expected:e}"
            );
        }
        // A trailing partial block is ignored, like the scalar kernel.
        let partial = &bytes[..bytes.len() - 1];
        let expected = vec_dot_q3k_q8k_scalar(partial, &activations);
        let actual = unsafe { vec_dot_q3k_q8k_neon(partial, &activations) };
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[test]
    fn q3k_dispatch_defaults_to_bitwise_neon() {
        if !crate::ops::has_neon() || crate::ops::quant::q3k_neon_dotprod_enabled() {
            return;
        }
        let mut block = vec![0u8; BLOCK_Q3K_SIZE];
        for (index, value) in block[..108].iter_mut().enumerate() {
            *value = (index * 131 + 53) as u8;
        }
        block[108..110].copy_from_slice(&crate::ops::f32_to_f16(0.125).to_le_bytes());
        let qs = std::array::from_fn(|index| (index * 193 + 29) as u8 as i8);
        let bsums = std::array::from_fn(|group| {
            qs[group * 16..group * 16 + 16]
                .iter()
                .map(|&v| v as i16)
                .sum()
        });
        let input = [BlockQ8K {
            d: 0.03125,
            qs,
            bsums,
        }];
        let expected = vec_dot_q3k_q8k_scalar(&block, &input);
        let actual = vec_dot_q3k_q8k(&block, &input);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "default Q3_K dispatch must keep the bit-exact NEON order"
        );
    }

    #[test]
    fn q3k_neon_dotprod_matches_scalar_within_rounding() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut bytes = Vec::new();
        let mut activations = Vec::new();
        for seed in 0..64usize {
            let mut block = vec![0u8; BLOCK_Q3K_SIZE];
            for (index, value) in block[..108].iter_mut().enumerate() {
                *value = (index * 131 + seed * 53) as u8;
            }
            block[108..110].copy_from_slice(
                &crate::ops::f32_to_f16(0.125 + (seed % 9) as f32 * 0.25).to_le_bytes(),
            );
            bytes.extend(block);
            let qs = std::array::from_fn(|index| (index * 193 + seed * 29) as u8 as i8);
            let bsums = std::array::from_fn(|group| {
                qs[group * 16..group * 16 + 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum()
            });
            activations.push(BlockQ8K {
                d: 0.03125 * (1.0 + (seed % 7) as f32),
                qs,
                bsums,
            });
        }
        for blocks in [1usize, 2, 9, 64] {
            let input = &activations[..blocks];
            let weights = &bytes[..blocks * BLOCK_Q3K_SIZE];
            let expected = vec_dot_q3k_q8k_scalar(weights, input);
            let actual = unsafe { vec_dot_q3k_q8k_neon_dotprod(weights, input) };
            let limit = expected.abs().max(1.0) * 1.0e-5;
            assert!(
                (actual - expected).abs() <= limit,
                "blocks={blocks}: dotprod={actual:e} scalar={expected:e} diff={:e} limit={limit:e}",
                (actual - expected).abs()
            );
        }
    }

    #[test]
    fn q6k_neon_matches_scalar_signed_scales_and_block_boundaries() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut bytes = Vec::new();
        let mut activations = Vec::new();
        for seed in 0..9usize {
            let mut block = vec![0u8; BLOCK_Q6K_SIZE];
            for (index, value) in block[..208].iter_mut().enumerate() {
                *value = (index * 131 + seed * 53) as u8;
            }
            block[208..]
                .copy_from_slice(&crate::ops::f32_to_f16(0.125 + seed as f32 * 0.25).to_le_bytes());
            bytes.extend(block);
            let qs = std::array::from_fn(|index| (index * 193 + seed * 29) as u8 as i8);
            let bsums = std::array::from_fn(|group| {
                qs[group * 16..group * 16 + 16]
                    .iter()
                    .map(|&v| v as i16)
                    .sum()
            });
            activations.push(BlockQ8K {
                d: 0.03125,
                qs,
                bsums,
            });
        }
        for blocks in [0, 1, 2, 9] {
            let input = &activations[..blocks];
            for length in [blocks * BLOCK_Q6K_SIZE, blocks * BLOCK_Q6K_SIZE + 1] {
                let length = length.min(bytes.len());
                let weights = &bytes[..length];
                let expected = vec_dot_q6k_q8k_scalar(weights, input);
                let neon = unsafe { vec_dot_q6k_q8k_neon(weights, input) };
                let dispatched = vec_dot_q6k_q8k(weights, input);
                let tolerance = 2e-5 * expected.abs().max(1.0);
                assert!(
                    (neon - expected).abs() <= tolerance,
                    "blocks={blocks}: {neon} != {expected}"
                );
                let reduced = unsafe { vec_dot_q6k_q8k_neon_impl::<true>(weights, input) };
                assert!((reduced - expected).abs() <= tolerance);
                assert!((dispatched - expected).abs() <= tolerance);
            }
        }
        let weights = &bytes[..bytes.len() - 1];
        let expected = vec_dot_q6k_q8k_scalar(weights, &activations);
        let actual = unsafe { vec_dot_q6k_q8k_neon(weights, &activations) };
        assert!((actual - expected).abs() <= 2e-5 * expected.abs().max(1.0));
    }

    /// Deterministic Q4_K block fixture: random-ish but reproducible
    /// weights with known scales/mins, so a NEON vs scalar mismatch
    /// shows up as a non-zero relative diff.
    /// The block fixtures multiply the byte index by a constant. The
    /// product is taken modulo 256 by the `& 0xff` at the end, so the
    /// wrapping is what the value was always meant to be -- but an `u8`
    /// multiplication panics in a debug build when it overflows, and this
    /// file's tests only ever ran in a release build (the CI runs them in
    /// debug, on the emulator). Hence `wrapping_mul` rather than `*`.
    fn make_block(seed: u8) -> Vec<u8> {
        let mut v = vec![0u8; BLOCK_Q4K_SIZE];
        // d=f16(0.7), dmin=f16(0.05)
        v[0..2].copy_from_slice(&crate::ops::f32_to_f16(0.7).to_le_bytes());
        v[2..4].copy_from_slice(&crate::ops::f32_to_f16(0.05).to_le_bytes());
        // 12 bytes packed scales/mins: use a deterministic pattern that
        // exercises the 6-bit unpacking.
        for i in 0..12 {
            v[4 + i] = (seed.wrapping_mul(7).wrapping_add((i as u8).wrapping_mul(3))) & 0x7f;
        }
        // 128 bytes of nibbles
        for i in 0..128 {
            v[16 + i] = (seed
                .wrapping_mul(13)
                .wrapping_add((i as u8).wrapping_mul(5)))
                & 0xff;
        }
        v
    }

    fn make_q8k(seed: u8) -> BlockQ8K {
        let d = 0.6 + seed as f32 * 0.01;
        let mut qs = [0i8; 256];
        for (i, q) in qs.iter_mut().enumerate() {
            let raw = (seed as usize * 31 + i * 17) % 255;
            *q = (raw as i16 - 127) as i8;
        }
        let mut bsums = [0i16; 16];
        for (i, b) in bsums.iter_mut().enumerate() {
            let raw = (seed as usize * 13 + i * 5) % 100;
            *b = (raw as i16 - 50) as i16;
        }
        BlockQ8K { d, qs, bsums }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_neon_matches_scalar_single_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for seed in 0..8u8 {
            let block = make_block(seed);
            let q8k = [make_q8k(seed)];
            let neon = unsafe { vec_dot_q4k_q8k_neon(&block, &q8k) };
            let scalar = vec_dot_q4k_q8k_scalar(&block, &q8k);
            let diff = (neon - scalar).abs();
            let rel = if scalar.abs() > 1e-3 {
                diff / scalar.abs()
            } else {
                diff
            };
            assert!(
                rel < 1e-3,
                "seed={seed}: neon={neon} scalar={scalar} rel={rel}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_neon_matches_scalar_multi_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut block = Vec::new();
        let mut q8k = Vec::new();
        for seed in 0..4u8 {
            block.extend(make_block(seed));
            q8k.push(make_q8k(seed));
        }
        let neon = unsafe { vec_dot_q4k_q8k_neon(&block, &q8k) };
        let scalar = vec_dot_q4k_q8k_scalar(&block, &q8k);
        let reduced = unsafe { vec_dot_q4k_q8k_neon_impl::<true>(&block, &q8k) };
        assert!((reduced - scalar).abs() < 1e-3 * scalar.abs().max(1.0));
        let diff = (neon - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "multi-block: neon={neon} scalar={scalar} rel={rel}"
        );
    }

    /// Deterministic Q5_K block fixture. The packed nibbles, the high bits
    /// and the six-bit scales and minimums all have to be exercised, so the
    /// fixture uses a pattern that puts a different bit in every group.
    fn make_q5k_block(seed: u8) -> Vec<u8> {
        let mut v = vec![0u8; BLOCK_Q5K_SIZE];
        v[0..2].copy_from_slice(&crate::ops::f32_to_f16(0.7).to_le_bytes());
        v[2..4].copy_from_slice(&crate::ops::f32_to_f16(0.05).to_le_bytes());
        // 12 bytes packed scales/mins: the six-bit unpacking has to be
        // exercised on both the low and the high halves.
        for i in 0..12 {
            v[4 + i] = (seed.wrapping_mul(7).wrapping_add((i as u8).wrapping_mul(3))) & 0xff;
        }
        // 32 bytes of high bits: one bit per group.
        for i in 0..32 {
            v[16 + i] = (seed
                .wrapping_mul(11)
                .wrapping_add((i as u8).wrapping_mul(5)))
                & 0xff;
        }
        // 128 bytes of packed nibbles.
        for i in 0..128 {
            v[48 + i] = (seed
                .wrapping_mul(13)
                .wrapping_add((i as u8).wrapping_mul(7)))
                & 0xff;
        }
        v
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q5k_neon_matches_scalar_single_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for seed in 0..8u8 {
            let block = make_q5k_block(seed);
            let q8k = [make_q8k(seed)];
            let neon = unsafe { vec_dot_q5k_q8k_neon(&block, &q8k) };
            let scalar = vec_dot_q5k_q8k_scalar(&block, &q8k);
            let diff = (neon - scalar).abs();
            let rel = if scalar.abs() > 1e-3 {
                diff / scalar.abs()
            } else {
                diff
            };
            assert!(
                rel < 1e-3,
                "seed={seed}: neon={neon} scalar={scalar} rel={rel}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q5k_neon_matches_scalar_multi_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut block = Vec::new();
        let mut q8k = Vec::new();
        for seed in 0..4u8 {
            block.extend(make_q5k_block(seed));
            q8k.push(make_q8k(seed));
        }
        let neon = unsafe { vec_dot_q5k_q8k_neon(&block, &q8k) };
        let scalar = vec_dot_q5k_q8k_scalar(&block, &q8k);
        let reduced = unsafe { vec_dot_q5k_q8k_neon_impl::<true>(&block, &q8k) };
        assert!((reduced - scalar).abs() < 1e-3 * scalar.abs().max(1.0));
        let diff = (neon - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "multi-block: neon={neon} scalar={scalar} rel={rel}"
        );
    }

    /// Deterministic Q6_K block fixture: 128 bytes of packed nibbles, 64
    /// bytes of two-bit high parts, 16 signed scales and the f16 delta.
    fn make_q6k_block(seed: u8) -> Vec<u8> {
        let mut v = vec![0u8; BLOCK_Q6K_SIZE];
        for i in 0..128 {
            v[i] = (seed.wrapping_mul(7).wrapping_add((i as u8).wrapping_mul(3))) & 0xff;
        }
        for i in 0..64 {
            v[128 + i] = (seed
                .wrapping_mul(11)
                .wrapping_add((i as u8).wrapping_mul(5)))
                & 0xff;
        }
        for i in 0..16 {
            v[192 + i] = (seed
                .wrapping_mul(13)
                .wrapping_add((i as u8).wrapping_mul(7))) as i8 as u8;
        }
        v[208..210].copy_from_slice(&crate::ops::f32_to_f16(0.9).to_le_bytes());
        v
    }

    /// The production dotprod kernel is not bit-identical to scalar, but the
    /// difference is well inside k-quant noise. These tests pin the fast path
    /// that `vec_dot_q6k_q8k()` actually dispatches to.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q6k_neon_dotprod_close_single_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for seed in 0..8u8 {
            let block = make_q6k_block(seed);
            let q8k = [make_q8k(seed)];
            let neon = unsafe { vec_dot_q6k_q8k_neon(&block, &q8k) };
            let scalar = vec_dot_q6k_q8k_scalar(&block, &q8k);
            let diff = (neon - scalar).abs();
            let rel = if scalar.abs() > 1e-3 {
                diff / scalar.abs()
            } else {
                diff
            };
            assert!(
                rel < 3e-3,
                "seed={seed}: dotprod={neon} scalar={scalar} rel={rel}"
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q6k_neon_dotprod_close_multi_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut block = Vec::new();
        let mut q8k = Vec::new();
        for seed in 0..4u8 {
            block.extend(make_q6k_block(seed));
            q8k.push(make_q8k(seed));
        }
        let neon = unsafe { vec_dot_q6k_q8k_neon(&block, &q8k) };
        let scalar = vec_dot_q6k_q8k_scalar(&block, &q8k);
        let diff = (neon - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 3e-3,
            "multi-block: dotprod={neon} scalar={scalar} rel={rel}"
        );
    }

    /// The bit-exact vmull kernel reproduces the scalar reference reduction
    /// lane-for-lane. This is the verification reference, not the production
    /// kernel; `vec_dot_q6k_q8k_neon` (dotprod) is faster but groups integers
    /// differently, so this test pins the path that is truly bit-identical.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q6k_neon_bits_match_scalar() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut block = Vec::new();
        let mut q8k = Vec::new();
        for seed in 0..8u8 {
            block.extend(make_q6k_block(seed));
            q8k.push(make_q8k(seed));
        }
        let neon = unsafe { vec_dot_q6k_q8k_neon_bits(&block, &q8k) };
        let scalar = vec_dot_q6k_q8k_scalar(&block, &q8k);
        assert_eq!(
            neon.to_bits(),
            scalar.to_bits(),
            "neon_bits={neon} scalar={scalar}"
        );
    }

    /// The production dotprod kernel reorganizes the integer grouping for
    /// throughput. It is mathematically equivalent to the scalar reference but
    /// not bit-identical; this test pins the tolerance the Vulkan self-check
    /// uses (3e-3, matching Q4_K/Q5_K).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q6k_neon_dotprod_close_to_scalar() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut block = Vec::new();
        let mut q8k = Vec::new();
        for seed in 0..8u8 {
            block.extend(make_q6k_block(seed));
            q8k.push(make_q8k(seed));
        }
        let neon = unsafe { vec_dot_q6k_q8k_neon(&block, &q8k) };
        let scalar = vec_dot_q6k_q8k_scalar(&block, &q8k);
        let diff = (neon - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(rel < 3e-3, "dotprod={neon} scalar={scalar} rel={rel}");
    }
}
