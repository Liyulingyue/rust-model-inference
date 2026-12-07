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
//! Five shaders are transcribed here:
//!
//! * `q4_k_matmul_tiled_dp4a.comp` keeps one F32 accumulator per token and
//!   folds the two terms of a super-block into it;
//! * `q5_k_matmul_tiled_dp4a.comp` keeps four F32 accumulators per token --
//!   one per position class inside a 32-value group -- plus a separate
//!   correction accumulator;
//! * `q6_k_matmul.comp` keeps four F32 lanes per row (one fused
//!   multiply-add each per super-block) and reduces them with the
//!   `vaddvq_f32` pairwise tree;
//! * `q2_k_matmul.comp` and `q3_k_matmul.comp` keep one F32 accumulator per
//!   row and transcribe their **scalar** kernels' order (the canonical
//!   order for those two formats): the integer `aux32`/`sumi` sums are
//!   exact, and the float epilogue is the scalar's -- eight unfused
//!   `total += d * float(aux)` terms, plus the minimum correction for
//!   Q2_K.
//!
//! This module needs no device and no GPU feature: it is pure arithmetic.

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

/// The Q2_K dot the row shader computes.
///
/// The canonical Q2_K order is the scalar kernel's
/// (`crate::ops::quant::vec_dot_q2k_q8k_scalar`), and the shader transcribes
/// it: `aux32[l]` (l = 4j+s) and `sumi` are exact integers, and the float
/// epilogue is the scalar's:
///
/// ```text
/// total += d * float(aux32[l])    // eight sequential unfused terms
/// total -= dmin * q8_scale * float(sumi)
/// ```
///
/// `d` is the one rounded product `f16 * q8_scale`; `dmin` stays raw and is
/// multiplied by the q8 scale inside the minimum term, left-associatively,
/// exactly as the scalar kernel writes it.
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

/// The Q3_K dot the row shader computes.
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

/// The Q6_K dot the row shader computes.
///
/// The canonical Q6_K order is the i32-first reference
/// (`crate::ops::quant::kquant_i32_first::vec_dot_q6k_q8k_i32_first`, the
/// dotprod NEON kernel's): four integer lanes per row, lane `l` owning the
/// positions `4l..4l+3` of every 16-element span, with each span's dot
/// folded in exact as `scales[8c+2g+h] * Σ_j (code-32)*act`. One fused
/// multiply-add joins each lane's running F32 sum per super-block, and the
/// row result is the `vaddvq_f32` pairwise tree.
pub(crate) fn q6_k_shader_dot(weight: &[u8], q8k: &[BlockQ8K]) -> f32 {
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

        // One fused multiply-add per lane per super-block, like vfmaq_n_f32.
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum = (lanes[lane] as f32).mul_add(d, *sum);
        }
    }
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

#[cfg(test)]
mod tests {
    use super::{
        q2_k_shader_dot, q3_k_shader_dot, q4_k_shader_dot, q5_k_shader_dot, q6_k_shader_dot,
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

    /// A deterministic pseudo-random stream of finite f16 values, two bytes
    /// per value, over the whole weight array.
    ///
    /// Q2_K/Q3_K's canonical order is their **scalar** kernel, whose f16
    /// decoder (`f16_from_bytes`) canonicalizes inf/NaN while the decoders
    /// the other kernels use preserve the payload -- so raw random bytes
    /// would compare two different NaNs. Pinning the exponent to a middle
    /// range keeps every value finite (and the products in range), which is
    /// also what real GGUF weights look like. All the f16 fields of the
    /// K-quant blocks sit at even offsets (80/82, 108, 208), so an f16
    /// stream laid over the array covers them.
    fn pseudo_random_f16(seed: u64, len: usize) -> Vec<u8> {
        let mut bytes = pseudo_random_bytes(seed, len);
        for pair in bytes.chunks_mut(2) {
            // The f16 layout is sign(1) exponent(5) mantissa(10); the
            // exponent is pinned to 15, the one of 1.0.
            let sign = pair[1] & 0x80;
            let mantissa = pair[1] & 0x03;
            pair[1] = sign | (0x0f << 2) | mantissa;
        }
        bytes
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

    /// The Q2_K shader arithmetic has to agree with the scalar kernel bit
    /// for bit -- the scalar order is the canonical Q2_K order.
    #[test]
    fn q2_k_shader_arithmetic_matches_the_scalar_order() {
        use crate::ops::quant::vec_dot_q2k_q8k_scalar;
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 200, 84 * 4);
            let input = activations(seed + 200, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q2k_q8k_scalar(&weights, &q8k);
            let actual = q2_k_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q2_K shader arithmetic differs from the scalar kernel (seed {seed}): \
                 shader={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The same for Q3_K.
    #[test]
    fn q3_k_shader_arithmetic_matches_the_scalar_order() {
        use crate::ops::quant::vec_dot_q3k_q8k_scalar;
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 300, 110 * 4);
            let input = activations(seed + 300, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q3k_q8k_scalar(&weights, &q8k);
            let actual = q3_k_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q3_K shader arithmetic differs from the scalar kernel (seed {seed}): \
                 shader={actual:e} scalar={expected:e}"
            );
        }
    }

    /// The Q6_K shader arithmetic has to agree with the shared order bit
    /// for bit.
    #[test]
    fn q6_k_shader_arithmetic_matches_the_shared_order() {
        use crate::ops::quant::kquant_i32_first::vec_dot_q6k_q8k_i32_first;
        for seed in 1..6u64 {
            let weights = pseudo_random_f16(seed + 400, 210 * 4);
            let input = activations(seed + 400, 256 * 4);
            let q8k: Vec<BlockQ8K> = quantize_row_q8_k(&input);
            let expected = vec_dot_q6k_q8k_i32_first(&weights, &q8k);
            let actual = q6_k_shader_dot(&weights, &q8k);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "Q6_K shader arithmetic differs from the shared order (seed {seed}): \
                 shader={actual:e} reference={expected:e}"
            );
        }
    }
}
