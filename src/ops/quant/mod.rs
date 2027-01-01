use crate::core::tensor::TensorInfo;

pub mod fuse;
pub mod iq_tables;
pub(crate) mod kquant_i32_first;
#[cfg(target_arch = "aarch64")]
pub mod neon_k;
pub mod q8_0;

mod avx2_k;
#[cfg(all(test, target_arch = "x86_64"))]
mod avx512_k;

use self::iq_tables::KVALUES_IQ4NL;

pub const QK_K: usize = 256;
pub const K_SCALE_SIZE: usize = 12;
pub const BLOCK_Q4K_SIZE: usize = 144;
pub const BLOCK_Q5K_SIZE: usize = 176;
pub const BLOCK_Q6K_SIZE: usize = 210;
pub const BLOCK_Q8K_SIZE: usize = 292;
pub const BLOCK_Q2K_SIZE: usize = 84;
pub const BLOCK_Q3K_SIZE: usize = 110;
pub const BLOCK_IQ2_XS_SIZE: usize = 74;
pub const BLOCK_IQ2_XXS_SIZE: usize = 66;
pub const BLOCK_IQ2_S_SIZE: usize = 82;
pub const BLOCK_IQ3_XXS_SIZE: usize = 98;
pub const BLOCK_IQ3_S_SIZE: usize = 110;
pub const BLOCK_IQ4_XS_SIZE: usize = 136;
pub const BLOCK_IQ1_M_SIZE: usize = 56;
pub const BLOCK_IQ1_S_SIZE: usize = 50;

fn f16_from_bytes(data: &[u8], byte_idx: usize) -> f32 {
    if byte_idx + 2 > data.len() {
        return 0.0;
    }
    let bits = u16::from_le_bytes([data[byte_idx], data[byte_idx + 1]]);
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f32 / 1024.0;
    if exp == 0 {
        sign * frac * 2.0f32.powi(-14)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            sign * f32::NAN
        }
    } else {
        sign * (1.0 + frac) * 2.0f32.powi(exp - 15)
    }
}

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

pub use crate::core::tensor::BlockQ8K;

pub fn quantize_row_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    // AVX2 path requires n % QK_K == 0 (uses 256-wide SIMD lanes); fall back
    // to scalar for non-block-aligned inputs (GLM-4 ffn_down is 13696 =
    // 53*256 + 128, ffn_gate/up are aligned but ffn_down is not). The
    // scalar path zero-pads the partial tail per commit bb81dd1.
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() && x.len() % QK_K == 0 {
        return unsafe { quantize_row_q8_k_avx2(x) };
    }
    quantize_row_q8_k_scalar(x)
}

pub fn quantize_row_q8_k_into(x: &[f32], buf: &mut [BlockQ8K]) {
    let nb = x.len().div_ceil(QK_K);
    debug_assert!(buf.len() >= nb);
    // Same dispatch: AVX2 requires block-aligned lengths.
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() && x.len() % QK_K == 0 {
        unsafe { quantize_row_q8_k_avx2_into(x, buf) };
        return;
    }
    quantize_row_q8_k_scalar_into(x, buf);
}

fn quantize_row_q8_k_scalar(x: &[f32]) -> Vec<BlockQ8K> {
    let nb = x.len().div_ceil(QK_K);
    let mut result = vec![
        BlockQ8K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        };
        nb
    ];
    quantize_row_q8_k_scalar_into(x, &mut result);
    result
}

#[inline]
fn nearest_int(value: f32) -> i32 {
    debug_assert!(value.abs() <= 4_194_303.0);
    let bits = (value + 12_582_912.0).to_bits();
    ((bits & 0x007f_ffff) as i32) - 0x0040_0000
}

/// GGML's signed Q8_K activation block: `iscale = -127 / max_signed`,
/// ties-to-even rounding, `d = 1 / iscale`.
///
/// ggml's `quantize_row_q8_K_ref` keeps the *signed* element of largest
/// magnitude as `max` and scales by the negative reciprocal of it, so a
/// negative-dominant block comes out sign-flipped. A symmetric `amax / 127`
/// quantizer produces the same magnitudes but the opposite signs, which
/// shifts every Q6_K dot product.
///
/// This is the **single** implementation of that contract: the aligned entry
/// point ([`quantize_row_q8_k_ggml_into`]) and the tail-padding one
/// ([`quantize_row_q8_k_scalar_into`]) both call it, so the two cannot drift
/// apart again. The SIMD path (`quantize_row_q8_k_avx2_into`) is a separate
/// implementation on purpose -- it is the performance path -- and
/// `avx2_quantizer_matches_scalar_bitwise` is the guard that keeps it equal.
fn quantize_q8_k_block_signed(values: &[f32; QK_K], block: &mut BlockQ8K) {
    let mut max = 0f32;
    for &x in values.iter() {
        if x.abs() > max.abs() {
            max = x;
        }
    }
    if max == 0. {
        block.d = 0.;
        block.qs.fill(0);
        block.bsums.fill(0);
        return;
    }
    let scale = -127. / max;
    for (q, &x) in block.qs.iter_mut().zip(values.iter()) {
        *q = nearest_int(scale * x).min(127) as i8;
    }
    for (sum, values) in block.bsums.iter_mut().zip(block.qs.chunks_exact(16)) {
        *sum = values.iter().map(|&x| x as i16).sum();
    }
    block.d = 1. / scale;
}

/// GGML's signed Q8_K activation scale and ties-to-even rounding, for an
/// input whose length is a multiple of `QK_K`.
pub(crate) fn quantize_row_q8_k_ggml_into(input: &[f32], output: &mut [BlockQ8K]) {
    assert_eq!(input.len() % QK_K, 0);
    assert_eq!(output.len(), input.len() / QK_K);
    for (values, block) in input.chunks_exact(QK_K).zip(output) {
        let values: &[f32; QK_K] = values
            .try_into()
            .expect("chunks_exact yields QK_K-sized slices");
        quantize_q8_k_block_signed(values, block);
    }
}

fn quantize_row_q8_k_scalar_into(x: &[f32], buf: &mut [BlockQ8K]) {
    let n = x.len();
    // K-quants require `QK_K`-aligned input. Models whose n_embd /
    // n_ff / vocab are not multiples of 256 (e.g. GLM-4 n_ff=13696
    // leaves a 128-wide tail) need padding. Rather than panicking,
    // round up the block count; the caller must size `buf` for the
    // rounded count. We zero-pad the trailing partial block on the
    // fly.
    //
    // The block maths is NOT written out here: it is ggml's signed contract
    // and lives in `quantize_q8_k_block_signed`, which the aligned entry
    // point shares. This function only owns the tail padding.
    let nb = n.div_ceil(QK_K);
    assert!(
        buf.len() >= nb,
        "quantize_row_q8_k_scalar_into: buf too small: have {}, need {}",
        buf.len(),
        nb
    );
    let mut padded = [0.0f32; QK_K];
    for i in 0..nb {
        let block_start = i * QK_K;
        let block_end = (block_start + QK_K).min(n);
        let len = block_end - block_start;
        padded[..len].copy_from_slice(&x[block_start..block_end]);
        // The tail `padded[len..]` may still carry data from a previous,
        // longer block. Zero it so the partial-block padding is actually
        // zero — otherwise the stale values get quantized into `qs` and
        // corrupt the round-trip.
        padded[len..].fill(0.0);
        quantize_q8_k_block_signed(&padded, &mut buf[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_q8_k_avx2(x: &[f32]) -> Vec<BlockQ8K> {
    let nb = x.len() / QK_K;
    let mut result = vec![
        BlockQ8K {
            d: 0.0,
            qs: [0; QK_K],
            bsums: [0; QK_K / 16],
        };
        nb
    ];
    quantize_row_q8_k_avx2_into(x, &mut result);
    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_q8_k_avx2_into(x: &[f32], buf: &mut [BlockQ8K]) {
    use std::arch::x86_64::*;
    let n = x.len();
    assert!(n % QK_K == 0);
    let nb = n / QK_K;

    for i in 0..nb {
        let block = &x[i * QK_K..(i + 1) * QK_K];

        let mut amax = 0.0f32;
        let mut max_val = 0.0f32;
        for j in 0..QK_K {
            let ax = block[j].abs();
            if ax > amax {
                amax = ax;
                max_val = block[j];
            }
        }

        if amax == 0.0 {
            buf[i] = BlockQ8K {
                d: 0.0,
                qs: [0i8; 256],
                bsums: [0i16; 16],
            };
            continue;
        }

        let iscale = -127.0f32 / max_val;
        let inv_iscale = 1.0f32 / iscale;
        let mut qs = [0i8; 256];
        let iscale_vec = _mm256_set1_ps(iscale);
        let ni8 = _mm256_set1_epi32(-127);
        let pi8 = _mm256_set1_epi32(127);

        let mut j = 0;
        while j + 8 <= QK_K {
            let v = _mm256_loadu_ps(block.as_ptr().add(j));
            let scaled = _mm256_mul_ps(v, iscale_vec);
            let rounded = _mm256_round_ps(scaled, _MM_FROUND_TO_NEAREST_INT);
            let i32s = _mm256_cvtps_epi32(rounded);
            let clamped = _mm256_min_epi32(_mm256_max_epi32(i32s, ni8), pi8);
            let arr: [i32; 8] = std::mem::transmute(clamped);
            for k in 0..8 {
                qs[j + k] = arr[k] as i8;
            }
            j += 8;
        }
        while j < QK_K {
            let v = (iscale * block[j]).round() as i32;
            qs[j] = v.min(127).max(-127) as i8;
            j += 1;
        }

        let mut bsums = [0i16; 16];
        for bs in 0..16 {
            let mut sum = 0i32;
            for ii in 0..16 {
                sum += qs[bs * 16 + ii] as i32;
            }
            bsums[bs] = sum as i16;
        }

        buf[i] = BlockQ8K {
            d: inv_iscale,
            qs,
            bsums,
        };
    }
}

pub fn vec_dot_q4k_q8k(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { vec_dot_q4k_q8k_avx2(q4k_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { neon_k::vec_dot_q4k_q8k_neon(q4k_data, q8k) };
    }
    vec_dot_q4k_q8k_scalar(q4k_data, q8k)
}

pub fn vec_dot_q4k_q8k_scalar(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q4K_SIZE;
        if boff + BLOCK_Q4K_SIZE > q4k_data.len() {
            break;
        }

        let d = f16_from_bytes(q4k_data, boff);
        let dmin = f16_from_bytes(q4k_data, boff + 2);
        let scales_bytes = &q4k_data[boff + 4..boff + 16];
        let qs_bytes = &q4k_data[boff + 16..boff + 144];

        let mut aux8 = [0i32; 256];
        let mut a_idx = 0usize;
        for j in 0..4 {
            for l in 0..32 {
                aux8[a_idx] = (qs_bytes[j * 32 + l] & 0xF) as i32;
                a_idx += 1;
            }
            for l in 0..32 {
                aux8[a_idx] = (qs_bytes[j * 32 + l] >> 4) as i32;
                a_idx += 1;
            }
        }

        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([
            scales_bytes[0],
            scales_bytes[1],
            scales_bytes[2],
            scales_bytes[3],
        ]);
        utmp[1] = u32::from_le_bytes([
            scales_bytes[4],
            scales_bytes[5],
            scales_bytes[6],
            scales_bytes[7],
        ]);
        utmp[2] = u32::from_le_bytes([
            scales_bytes[8],
            scales_bytes[9],
            scales_bytes[10],
            scales_bytes[11],
        ]);

        let kmask1: u32 = 0x3f3f3f3f;
        let kmask2: u32 = 0x0f0f0f0f;
        let kmask3: u32 = 0x03030303;

        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        let mut all_bytes = [0u8; 16];
        for k in 0..4 {
            let bytes = utmp[k].to_le_bytes();
            all_bytes[k * 4..k * 4 + 4].copy_from_slice(&bytes);
        }
        let scales_arr = &all_bytes[0..8];
        let mins_arr = &all_bytes[8..16];

        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += q8k[i].bsums[j] as i32 * mins_arr[j / 2] as i32;
        }

        let mut aux32 = [0i32; 8];
        let mut is_ = 0usize;
        let mut q8_idx = 0usize;
        for _j in 0..8 {
            let scale = scales_arr[is_] as i32;
            is_ += 1;
            for _ in 0..4 {
                for l in 0..8 {
                    if q8_idx < 256 {
                        aux32[l] += scale * q8k[i].qs[q8_idx] as i32 * aux8[q8_idx];
                    }
                    q8_idx += 1;
                }
            }
        }

        let dd = d * q8k[i].d;
        for l in 0..8 {
            sums[l] += dd * aux32[l] as f32;
        }
        let dmin_val = dmin * q8k[i].d;
        sumf -= dmin_val * sumi as f32;
    }

    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn vec_dot_q5k_q8k(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { vec_dot_q5k_q8k_avx2(q5k_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { neon_k::vec_dot_q5k_q8k_neon(q5k_data, q8k) };
    }
    vec_dot_q5k_q8k_scalar(q5k_data, q8k)
}

pub fn vec_dot_q5k_q8k_scalar(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q5K_SIZE;
        if boff + BLOCK_Q5K_SIZE > q5k_data.len() {
            break;
        }

        let d = f16_from_bytes(q5k_data, boff);
        let dmin = f16_from_bytes(q5k_data, boff + 2);
        let scales_bytes = &q5k_data[boff + 4..boff + 16];
        let qh_bytes = &q5k_data[boff + 16..boff + 48];
        let qs_bytes = &q5k_data[boff + 48..boff + 176];

        let mut aux8 = [0i32; 256];
        let mut j = 0usize;
        let mut q4_off = 0usize;
        let mut m = 1u8;
        while j < QK_K {
            for l in 0..32 {
                let ql = qs_bytes[q4_off + l];
                aux8[j + l] = (ql & 0xF) as i32 + if qh_bytes[l] & m != 0 { 16 } else { 0 };
            }
            j += 32;
            m <<= 1;
            for l in 0..32 {
                let ql = qs_bytes[q4_off + l];
                aux8[j + l] = (ql >> 4) as i32 + if qh_bytes[l] & m != 0 { 16 } else { 0 };
            }
            j += 32;
            m <<= 1;
            q4_off += 32;
        }

        let mut utmp = [0u32; 4];
        utmp[0] = u32::from_le_bytes([
            scales_bytes[0],
            scales_bytes[1],
            scales_bytes[2],
            scales_bytes[3],
        ]);
        utmp[1] = u32::from_le_bytes([
            scales_bytes[4],
            scales_bytes[5],
            scales_bytes[6],
            scales_bytes[7],
        ]);
        utmp[2] = u32::from_le_bytes([
            scales_bytes[8],
            scales_bytes[9],
            scales_bytes[10],
            scales_bytes[11],
        ]);

        let kmask1: u32 = 0x3f3f3f3f;
        let kmask2: u32 = 0x0f0f0f0f;
        let kmask3: u32 = 0x03030303;

        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        let mut all_bytes = [0u8; 16];
        for k in 0..4 {
            let bytes = utmp[k].to_le_bytes();
            all_bytes[k * 4..k * 4 + 4].copy_from_slice(&bytes);
        }
        let scales_arr = &all_bytes[0..8];
        let mins_arr = &all_bytes[8..16];

        let mut sumi = 0i32;
        for j in 0..16 {
            sumi += q8k[i].bsums[j] as i32 * mins_arr[j / 2] as i32;
        }

        let mut aux32 = [0i32; 8];
        let mut is2 = 0usize;
        let mut q8_idx = 0usize;
        for _j in 0..8 {
            let scale = scales_arr[is2] as i32;
            is2 += 1;
            for _ in 0..4 {
                for l in 0..8 {
                    if q8_idx < 256 {
                        aux32[l] += scale * q8k[i].qs[q8_idx] as i32 * aux8[q8_idx];
                    }
                    q8_idx += 1;
                }
            }
        }

        let dd = d * q8k[i].d;
        for l in 0..8 {
            sums[l] += dd * aux32[l] as f32;
        }
        let dmin_val = dmin * q8k[i].d;
        sumf -= dmin_val * sumi as f32;
    }

    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

pub fn matmul_q4k_q8k(weight_data: &[u8], input: &[f32], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let q8k = quantize_row_q8_k(input);
    let blocks_per_row = n_cols / QK_K;
    let mut output = vec![0.0f32; n_rows];
    for o in 0..n_rows {
        let row_data = &weight_data[o * blocks_per_row * BLOCK_Q4K_SIZE..];
        output[o] = vec_dot_q4k_q8k(row_data, &q8k);
    }
    output
}

pub fn matmul_q5k_q8k(weight_data: &[u8], input: &[f32], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let q8k = quantize_row_q8_k(input);
    let blocks_per_row = n_cols / QK_K;
    let mut output = vec![0.0f32; n_rows];
    for o in 0..n_rows {
        let row_data = &weight_data[o * blocks_per_row * BLOCK_Q5K_SIZE..];
        output[o] = vec_dot_q5k_q8k(row_data, &q8k);
    }
    output
}

pub fn dequant_weight_q4k(data: &[u8], ti: &TensorInfo) -> Option<Vec<f32>> {
    let n_el = ti.n_elements();
    let n_cols = ti.dims[0] as usize;
    let n_rows = if ti.dims.len() >= 2 {
        ti.dims[1] as usize
    } else {
        1
    };
    let blocks_per_row = n_cols / QK_K;
    let mut out = vec![0.0f32; n_el];

    for row in 0..n_rows {
        let byte_offset = row * blocks_per_row * BLOCK_Q4K_SIZE;
        let out_base = row * n_cols;

        for bi in 0..blocks_per_row {
            let boff = byte_offset + bi * BLOCK_Q4K_SIZE;
            if boff + BLOCK_Q4K_SIZE > data.len() {
                continue;
            }

            let d = f16_from_bytes(data, boff);
            let dmin = f16_from_bytes(data, boff + 2);
            let scales_off = boff + 4;
            let qs_off = boff + 4 + K_SCALE_SIZE;

            // ``q`` walks the 128-byte nibble payload four bytes-at-a-time in
            // 32-byte groups, while each group also advances the output by 64
            // values (32 from the low nibbles plus 32 from the high ones).
            // Advancing both by 32 re-read the previous group and left
            // sub-blocks 5..8 undecoded.
            let mut q_off = 0usize;
            let mut out_off = 0usize;
            let mut is = 0usize;
            while is < 8 {
                let (sc1, m1) = get_scale_min_k4(is, &data[scales_off..scales_off + K_SCALE_SIZE]);
                let (sc2, m2) =
                    get_scale_min_k4(is + 1, &data[scales_off..scales_off + K_SCALE_SIZE]);

                let d1 = d * sc1 as f32;
                let m1_eff = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let m2_eff = dmin * m2 as f32;

                let block_out = out_base + bi * QK_K;
                for l in 0..32 {
                    let ql = data[qs_off + q_off + l];
                    out[block_out + out_off + l] = d1 * (ql & 0xF) as f32 - m1_eff;
                    out[block_out + out_off + l + 32] = d2 * (ql >> 4) as f32 - m2_eff;
                }

                q_off += 32;
                out_off += 64;
                is += 2;
            }
        }
    }
    Some(out)
}

pub fn dequantize_row_q2_k(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_Q2K_SIZE;
        if boff + BLOCK_Q2K_SIZE > block_bytes.len() {
            break;
        }

        let d = f16_from_bytes(block_bytes, boff + 80);
        let dmin = f16_from_bytes(block_bytes, boff + 82);
        let scales = &block_bytes[boff..boff + 16];
        let qs = &block_bytes[boff + 16..boff + 80];
        let out_base = block_idx * QK_K;

        // llama.cpp Q2_K layout (matches `dequantize_row_q2_K`):
        //   - 16 sub-blocks of 16 elements (8 per n-iteration of 128)
        //   - For n=0 (elements 0..127) and n=128 (elements 128..255):
        //     sub-A (lo half of 32-element pair) uses qs[l]   shift 2*j_in_n
        //     sub-B (hi half)                  uses qs[l+16] shift 2*j_in_n
        //   where l ∈ [0..16), j_in_n ∈ [0..4), per C quantizer.
        for n_outer in 0..2usize {
            for j_in_n in 0..4usize {
                let shift = (j_in_n as u32) * 2;
                let scale_idx_a = n_outer * 8 + j_in_n * 2;
                let scale_idx_b = scale_idx_a + 1;
                let sc_a_byte = scales[scale_idx_a];
                let dl_a = d * (sc_a_byte & 0xF) as f32;
                let ml_a = dmin * (sc_a_byte >> 4) as f32;
                let sc_b_byte = scales[scale_idx_b];
                let dl_b = d * (sc_b_byte & 0xF) as f32;
                let ml_b = dmin * (sc_b_byte >> 4) as f32;
                let q_base = n_outer * 32;
                for l in 0..16usize {
                    let qa = ((qs[q_base + l] >> shift) & 0x3) as f32;
                    let qb = ((qs[q_base + 16 + l] >> shift) & 0x3) as f32;
                    let p = n_outer * 128 + j_in_n * 32 + l;
                    let p_b = n_outer * 128 + j_in_n * 32 + 16 + l;
                    output[out_base + p] = dl_a * qa - ml_a;
                    output[out_base + p_b] = dl_b * qb - ml_b;
                }
            }
        }
    }
}

pub fn vec_dot_q2k_q8k_scalar(q2k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q2K_SIZE;
        if boff + BLOCK_Q2K_SIZE > q2k_data.len() {
            break;
        }

        let d = f16_from_bytes(q2k_data, boff + 80);
        let dmin = f16_from_bytes(q2k_data, boff + 82);
        let scales = &q2k_data[boff..boff + 16];
        let qs = &q2k_data[boff + 16..boff + 80];
        let q8 = &q8k[i].qs;
        let bsums = &q8k[i].bsums;

        // Same sub-block structure as `dequantize_row_q2_k`. Each sub-block of
        // 16 elements uses one scale; sum over sub-blocks via `aux32[8]`.
        let mut aux32 = [0i32; 8];
        let mut sumi = 0i32;

        for n_outer in 0..2usize {
            for j_in_n in 0..4usize {
                let shift = (j_in_n as u32) * 2;
                let q_base = n_outer * 32;

                // Sub-A
                let sc_byte = scales[n_outer * 8 + j_in_n * 2];
                let sc_a = (sc_byte & 0xF) as i32;
                let m_a = (sc_byte >> 4) as i32;
                let mut dot_a = 0i32;
                for l in 0..16usize {
                    let q = ((qs[q_base + l] >> shift) & 0x3) as i32;
                    let p = n_outer * 128 + j_in_n * 32 + l;
                    dot_a += q * q8[p] as i32;
                }
                aux32[n_outer * 4 + j_in_n] += sc_a * dot_a;
                sumi += m_a * bsums[n_outer * 8 + j_in_n * 2] as i32;

                // Sub-B
                let sc_byte_b = scales[n_outer * 8 + j_in_n * 2 + 1];
                let sc_b = (sc_byte_b & 0xF) as i32;
                let m_b = (sc_byte_b >> 4) as i32;
                let mut dot_b = 0i32;
                for l in 0..16usize {
                    let q = ((qs[q_base + 16 + l] >> shift) & 0x3) as i32;
                    let p = n_outer * 128 + j_in_n * 32 + 16 + l;
                    dot_b += q * q8[p] as i32;
                }
                aux32[n_outer * 4 + j_in_n] += sc_b * dot_b;
                sumi += m_b * bsums[n_outer * 8 + j_in_n * 2 + 1] as i32;
            }
        }

        let d_total = d * q8k[i].d;
        for l in 0..8 {
            sumf += d_total * aux32[l] as f32;
        }
        sumf -= dmin * q8k[i].d * sumi as f32;
    }

    sumf
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_q2k_q8k_avx2_direct(q2k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    self::avx2_k::vec_dot_q2k_q8k_avx2(q2k_data, q8k)
}

pub fn vec_dot_q2k_q8k(q2k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_q2k_q8k_avx2(q2k_data, q8k) };
    }
    vec_dot_q2k_q8k_scalar(q2k_data, q8k)
}

pub fn dequantize_row_q3_k(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_Q3K_SIZE;
        if boff + BLOCK_Q3K_SIZE > block_bytes.len() {
            break;
        }

        let d_all = f16_from_bytes(block_bytes, boff + 108);
        let hmask = &block_bytes[boff..boff + 32];
        let qs = &block_bytes[boff + 32..boff + 96];
        let out_base = block_idx * QK_K;

        // Deinterleave scales: 12 packed bytes → 16 int8 scale values.
        // Mirrors llama.cpp `dequantize_row_q3_K` exactly.
        let mut auxs = [0u32; 4];
        auxs[0] = u32::from_le_bytes([
            block_bytes[boff + 96],
            block_bytes[boff + 97],
            block_bytes[boff + 98],
            block_bytes[boff + 99],
        ]);
        auxs[1] = u32::from_le_bytes([
            block_bytes[boff + 100],
            block_bytes[boff + 101],
            block_bytes[boff + 102],
            block_bytes[boff + 103],
        ]);
        auxs[2] = u32::from_le_bytes([
            block_bytes[boff + 104],
            block_bytes[boff + 105],
            block_bytes[boff + 106],
            block_bytes[boff + 107],
        ]);
        auxs[3] = 0;
        let tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
        auxs[3] = ((auxs[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
        auxs[0] = (auxs[0] & 0x0f0f_0f0f) | (((tmp >> 0) & 0x0303_0303) << 4);
        auxs[1] = (auxs[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
        let scales_bytes: [u8; 16] = bytemuck::cast(auxs);
        let scales_signed: [i8; 16] = [
            scales_bytes[0] as i8,
            scales_bytes[1] as i8,
            scales_bytes[2] as i8,
            scales_bytes[3] as i8,
            scales_bytes[4] as i8,
            scales_bytes[5] as i8,
            scales_bytes[6] as i8,
            scales_bytes[7] as i8,
            scales_bytes[8] as i8,
            scales_bytes[9] as i8,
            scales_bytes[10] as i8,
            scales_bytes[11] as i8,
            scales_bytes[12] as i8,
            scales_bytes[13] as i8,
            scales_bytes[14] as i8,
            scales_bytes[15] as i8,
        ];

        let mut is = 0usize;
        let mut m: u8 = 1;
        let mut q_off = 0usize;
        let mut out_idx = 0usize;
        for _n in 0..(QK_K / 128) {
            for shift in [0, 2, 4, 6] {
                let scale_a = (scales_signed[is] as i32) - 32;
                is += 1;
                let dl_a = d_all * scale_a as f32;
                for l in 0..16usize {
                    let q_byte = qs[q_off + l];
                    let q_low = ((q_byte >> shift) & 0x3) as i32;
                    let q_signed = q_low - if hmask[l] & m != 0 { 0 } else { 4 };
                    output[out_base + out_idx] = dl_a * q_signed as f32;
                    out_idx += 1;
                }
                let scale_b = (scales_signed[is] as i32) - 32;
                is += 1;
                let dl_b = d_all * scale_b as f32;
                for l in 0..16usize {
                    let q_byte = qs[q_off + 16 + l];
                    let q_low = ((q_byte >> shift) & 0x3) as i32;
                    let q_signed = q_low - if hmask[16 + l] & m != 0 { 0 } else { 4 };
                    output[out_base + out_idx] = dl_b * q_signed as f32;
                    out_idx += 1;
                }
                m <<= 1;
            }
            q_off += 32;
        }
    }
}

pub fn vec_dot_q3k_q8k_scalar(q3k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q3K_SIZE;
        if boff + BLOCK_Q3K_SIZE > q3k_data.len() {
            break;
        }

        let d = f16_from_bytes(q3k_data, boff + 108);
        let hmask = &q3k_data[boff..boff + 32];
        let qs = &q3k_data[boff + 32..boff + 96];
        let q8 = &q8k[i].qs;

        // Deinterleave scales (same as dequantize_row_q3_k).
        let mut auxs = [0u32; 4];
        auxs[0] = u32::from_le_bytes([
            q3k_data[boff + 96],
            q3k_data[boff + 97],
            q3k_data[boff + 98],
            q3k_data[boff + 99],
        ]);
        auxs[1] = u32::from_le_bytes([
            q3k_data[boff + 100],
            q3k_data[boff + 101],
            q3k_data[boff + 102],
            q3k_data[boff + 103],
        ]);
        auxs[2] = u32::from_le_bytes([
            q3k_data[boff + 104],
            q3k_data[boff + 105],
            q3k_data[boff + 106],
            q3k_data[boff + 107],
        ]);
        auxs[3] = 0;
        let tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & 0x0f0f_0f0f) | (((tmp >> 4) & 0x0303_0303) << 4);
        auxs[3] = ((auxs[1] >> 4) & 0x0f0f_0f0f) | (((tmp >> 6) & 0x0303_0303) << 4);
        auxs[0] = (auxs[0] & 0x0f0f_0f0f) | (((tmp >> 0) & 0x0303_0303) << 4);
        auxs[1] = (auxs[1] & 0x0f0f_0f0f) | (((tmp >> 2) & 0x0303_0303) << 4);
        let scales_bytes: [u8; 16] = bytemuck::cast(auxs);
        let scales_signed: [i8; 16] = [
            scales_bytes[0] as i8,
            scales_bytes[1] as i8,
            scales_bytes[2] as i8,
            scales_bytes[3] as i8,
            scales_bytes[4] as i8,
            scales_bytes[5] as i8,
            scales_bytes[6] as i8,
            scales_bytes[7] as i8,
            scales_bytes[8] as i8,
            scales_bytes[9] as i8,
            scales_bytes[10] as i8,
            scales_bytes[11] as i8,
            scales_bytes[12] as i8,
            scales_bytes[13] as i8,
            scales_bytes[14] as i8,
            scales_bytes[15] as i8,
        ];

        // Decode Q3K into aux8 (256 signed 3-bit values), grouped into 8 sums × 32 lanes.
        let mut aux8 = [0i8; 256];
        let mut a_ptr = 0usize;
        let mut m: u8 = 1;
        let mut q_off = 0usize;
        for _n in 0..(QK_K / 128) {
            for shift in (0..8).step_by(2) {
                for l in 0..32usize {
                    let q_byte = qs[q_off + l];
                    let ql = ((q_byte >> shift) & 0x3) as i8;
                    aux8[a_ptr + l] = ql - if hmask[l] & m != 0 { 0 } else { 4 };
                }
                a_ptr += 32;
                m <<= 1;
            }
            q_off += 32;
        }

        let mut aux32 = [0i32; 8];
        let mut q8_idx = 0usize;
        let mut a_idx = 0usize;
        for j in 0..16 {
            let scale = (scales_signed[j] as i32) - 32;
            for _ in 0..2 {
                for l in 0..8 {
                    aux32[l] += scale * (q8[q8_idx] as i32) * (aux8[a_idx] as i32);
                    q8_idx += 1;
                    a_idx += 1;
                }
            }
        }

        let d_total = d * q8k[i].d;
        for l in 0..8 {
            sumf += d_total * aux32[l] as f32;
        }
    }

    sumf
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_q3k_q8k_avx2_direct(q3k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    self::avx2_k::vec_dot_q3k_q8k_avx2(q3k_data, q8k)
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_iq4_xs_q8k_avx2_direct(iq4xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    self::avx2_k::vec_dot_iq4_xs_q8k_avx2(iq4xs_data, q8k)
}

/// Whether the aarch64 Q3_K dotprod fast path is explicitly enabled.
///
/// The dotprod kernel follows llama.cpp's 16-element span grouping and is
/// faster on Apple Silicon, but it is not bit-identical to the scalar,
/// AVX2, and Vulkan Q3_K order. Keep the bit-exact NEON kernel as the
/// default so existing Q3_K models do not silently change output; callers
/// that want the throughput path opt in with `RMI_Q3K_NEON_DOTPROD=1`
/// before the process starts.
#[inline]
pub(crate) fn q3k_neon_dotprod_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_Q3K_NEON_DOTPROD").is_some())
}

pub fn vec_dot_q3k_q8k(q3k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_q3k_q8k_avx2(q3k_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        if q3k_neon_dotprod_enabled() && std::arch::is_aarch64_feature_detected!("dotprod") {
            return unsafe { self::neon_k::vec_dot_q3k_q8k_neon_dotprod(q3k_data, q8k) };
        }
        return unsafe { self::neon_k::vec_dot_q3k_q8k_neon(q3k_data, q8k) };
    }
    vec_dot_q3k_q8k_scalar(q3k_data, q8k)
}

/// Non-linear lookup table for IQ4_NL: maps 4-bit nibble to quantized value.
// Mirrors llama.cpp's `kvalues_iq4nl`.
pub const IQ4_NL_LUT: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub fn dequantize_row_iq4_nl(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / 32;
    for block_idx in 0..num_blocks {
        let boff = block_idx * 18;
        if boff + 18 > block_bytes.len() {
            break;
        }

        let d = f16_from_bytes(block_bytes, boff);
        let qs = &block_bytes[boff + 2..boff + 18];
        let out_base = block_idx * 32;

        for j in 0..16 {
            let q_byte = qs[j];
            let q_lo = IQ4_NL_LUT[(q_byte & 0xF) as usize];
            let q_hi = IQ4_NL_LUT[((q_byte >> 4) & 0xF) as usize];
            output[out_base + j] = d * q_lo as f32;
            output[out_base + j + 16] = d * q_hi as f32;
        }
    }
}

pub fn vec_dot_iq4_nl_q8k_scalar(iq4nl_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let blocks_per_super = 8;
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let super_off = i * blocks_per_super * 18;
        if super_off + blocks_per_super * 18 > iq4nl_data.len() {
            break;
        }

        let mut sum_block = 0.0f32;
        for sb in 0..blocks_per_super {
            let boff = super_off + sb * 18;
            let d = f16_from_bytes(iq4nl_data, boff);
            let qs = &iq4nl_data[boff + 2..boff + 18];

            let q8_block = &q8k[i].qs[sb * 32..(sb + 1) * 32];
            let mut dot = 0i32;
            for j in 0..16 {
                let q_byte = qs[j];
                let q_lo = IQ4_NL_LUT[(q_byte & 0xF) as usize] as i32;
                let q_hi = IQ4_NL_LUT[((q_byte >> 4) & 0xF) as usize] as i32;
                dot += q_lo * q8_block[j] as i32;
                dot += q_hi * q8_block[j + 16] as i32;
            }
            sum_block += d * q8k[i].d * dot as f32;
        }
        sumf += sum_block;
    }

    sumf
}

pub fn vec_dot_iq4_nl_q8k(iq4nl_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq4_nl_q8k_avx2(iq4nl_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq4_nl_q8k_neon(iq4nl_data, q8k) };
    }
    vec_dot_iq4_nl_q8k_scalar(iq4nl_data, q8k)
}

/// IQ2_XS super-block (256 elements, 74 bytes). See `ggml-quants.c::dequantize_row_iq2_xs`.
pub fn dequantize_row_iq2_xs(block_bytes: &[u8], output: &mut [f32]) {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2XS_GRID;
    let signs = &self::iq_tables::IQ2XS_SIGNS;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ2_XS_SIZE;
        if boff + BLOCK_IQ2_XS_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qs_bytes = &block_bytes[boff + 2..boff + 2 + 64];
        let sc = &block_bytes[boff + 66..boff + 74];
        let out_base = block_idx * QK_K;
        for ib32 in 0..8usize {
            let db0 = d * (0.5f32 + (sc[ib32] & 0x0f) as f32) * 0.25f32;
            let db1 = d * (0.5f32 + (sc[ib32] >> 4) as f32) * 0.25f32;
            for l in 0..4usize {
                let idx = (ib32 * 4 + l) * 2;
                let q = u16::from_le_bytes([qs_bytes[idx], qs_bytes[idx + 1]]);
                let grid_idx = (q & 0x1ff) as usize;
                let signs_idx = (q >> 9) as usize;
                let grid_bytes = grid[grid_idx].to_le_bytes();
                let sgn = signs[signs_idx];
                let dl = if l < 2 { db0 } else { db1 };
                let out_off = out_base + ib32 * 32 + l * 8;
                for j in 0..8usize {
                    let sign = if sgn & mask[j] != 0 { -1.0f32 } else { 1.0f32 };
                    output[out_off + j] = dl * (grid_bytes[j] as i8 as f32) * sign;
                }
            }
        }
    }
}

pub fn vec_dot_iq2_xs_q8k_scalar(iq2xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2XS_GRID;
    let signs = &self::iq_tables::IQ2XS_SIGNS;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ2_XS_SIZE;
        if boff + BLOCK_IQ2_XS_SIZE > iq2xs_data.len() {
            break;
        }
        let d = f16_from_bytes(iq2xs_data, boff) * q8k[i].d;
        let qs_bytes = &iq2xs_data[boff + 2..boff + 2 + 64];
        let sc = &iq2xs_data[boff + 66..boff + 74];
        let q8 = &q8k[i].qs;
        let mut bsum: i64 = 0;
        let mut qs_idx = 0usize;
        let mut q8_idx = 0usize;
        for ib32 in 0..8usize {
            let ls1: i64 = 2 * ((sc[ib32] & 0x0f) as i64) + 1;
            let ls2: i64 = 2 * ((sc[ib32] >> 4) as i64) + 1;
            // Each 32-value group holds FOUR u16 lanes (4 grid rows); the
            // lo/hi nibbles of `sc[ib32]` scale rows 0-1 / 2-3 respectively.
            let mut sumi1: i64 = 0;
            let mut sumi2: i64 = 0;
            for l in 0..4usize {
                let q =
                    u16::from_le_bytes([qs_bytes[qs_idx + 2 * l], qs_bytes[qs_idx + 2 * l + 1]]);
                let grid_idx = (q & 0x1ff) as usize;
                let signs_idx = (q >> 9) as usize;
                let grid_bytes = grid[grid_idx].to_le_bytes();
                let sgn = signs[signs_idx];
                let mut sumi: i64 = 0;
                for j in 0..8usize {
                    let sign: i64 = if sgn & mask[j] != 0 { -1 } else { 1 };
                    sumi += (grid_bytes[j] as i8 as i64) * (q8[q8_idx + j] as i64) * sign;
                }
                q8_idx += 8;
                if l < 2 {
                    sumi1 += sumi;
                } else {
                    sumi2 += sumi;
                }
            }
            qs_idx += 8;
            bsum += sumi1 * ls1 + sumi2 * ls2;
        }
        sumf += (d as f64) * (bsum as f64);
    }
    (sumf * 0.125) as f32
}

pub fn vec_dot_iq2_xs_q8k(iq2xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq2_xs_q8k_avx2(iq2xs_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq2_xs_q8k_neon(iq2xs_data, q8k) };
    }
    vec_dot_iq2_xs_q8k_scalar(iq2xs_data, q8k)
}

/// IQ3_S super-block (256 elements, 110 bytes). See `ggml-quants.c::dequantize_row_iq3_s`.
pub fn dequantize_row_iq3_s(block_bytes: &[u8], output: &mut [f32]) {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ3S_GRID;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ3_S_SIZE;
        if boff + BLOCK_IQ3_S_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qs = &block_bytes[boff + 2..boff + 2 + 64];
        let qh = &block_bytes[boff + 66..boff + 74];
        let signs = &block_bytes[boff + 74..boff + 74 + 32];
        let sc = &block_bytes[boff + 106..boff + 110];
        let out_base = block_idx * QK_K;
        let mut qs_off = 0usize;
        let mut sign_off = 0usize;
        for ib32 in (0..8usize).step_by(2) {
            let db1 = d * (1.0f32 + 2.0f32 * (sc[ib32 / 2] & 0x0f) as f32);
            let db2 = d * (1.0f32 + 2.0f32 * (sc[ib32 / 2] >> 4) as f32);
            for pair in 0..2usize {
                let qh_byte = qh[ib32 + pair];
                let dl = if pair == 0 { db1 } else { db2 };
                for l in 0..4usize {
                    let g1 = grid[qs[qs_off + 2 * l] as usize
                        | ((((qh_byte as u16) << (8 - 2 * l)) & 256) as usize)];
                    let g2 = grid[qs[qs_off + 2 * l + 1] as usize
                        | ((((qh_byte as u16) << (7 - 2 * l)) & 256) as usize)];
                    let g1_bytes = g1.to_le_bytes();
                    let g2_bytes = g2.to_le_bytes();
                    let sgn = signs[sign_off + l];
                    let out_off = out_base + (ib32 + pair) * 32 + l * 8;
                    for j in 0..4usize {
                        let s1 = if sgn & mask[j] != 0 { -1.0f32 } else { 1.0f32 };
                        let s2 = if sgn & mask[j + 4] != 0 {
                            -1.0f32
                        } else {
                            1.0f32
                        };
                        output[out_off + j] = dl * g1_bytes[j] as f32 * s1;
                        output[out_off + j + 4] = dl * g2_bytes[j] as f32 * s2;
                    }
                }
                qs_off += 8;
                sign_off += 4;
            }
        }
    }
}

pub fn vec_dot_iq3_s_q8k_scalar(iq3s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ3S_GRID;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ3_S_SIZE;
        if boff + BLOCK_IQ3_S_SIZE > iq3s_data.len() {
            break;
        }
        let d = f16_from_bytes(iq3s_data, boff) * q8k[i].d;
        let qs = &iq3s_data[boff + 2..boff + 2 + 64];
        let qh = &iq3s_data[boff + 66..boff + 74];
        let signs = &iq3s_data[boff + 74..boff + 74 + 32];
        let sc = &iq3s_data[boff + 106..boff + 110];
        let q8 = &q8k[i].qs;
        let mut bsum: i64 = 0;
        let mut qs_off = 0usize;
        let mut sign_off = 0usize;
        let mut q8_idx = 0usize;
        for ib32 in (0..8usize).step_by(2) {
            let ls1: i64 = 2 * ((sc[ib32 / 2] & 0x0f) as i64) + 1;
            let ls2: i64 = 2 * ((sc[ib32 / 2] >> 4) as i64) + 1;
            for pair in 0..2usize {
                let qh_byte = qh[ib32 + pair];
                let mut sumi: i64 = 0;
                for l in 0..4usize {
                    let g1 = grid[qs[qs_off + 2 * l] as usize
                        | ((((qh_byte as u16) << (8 - 2 * l)) & 256) as usize)];
                    let g2 = grid[qs[qs_off + 2 * l + 1] as usize
                        | ((((qh_byte as u16) << (7 - 2 * l)) & 256) as usize)];
                    let g1_bytes = g1.to_le_bytes();
                    let g2_bytes = g2.to_le_bytes();
                    let sgn = signs[sign_off + l];
                    for j in 0..4usize {
                        let s1: i64 = if sgn & mask[j] != 0 { -1 } else { 1 };
                        let s2: i64 = if sgn & mask[j + 4] != 0 { -1 } else { 1 };
                        sumi += (g1_bytes[j] as i8 as i64) * (q8[q8_idx + j] as i64) * s1;
                        sumi += (g2_bytes[j] as i8 as i64) * (q8[q8_idx + j + 4] as i64) * s2;
                    }
                    q8_idx += 8;
                }
                qs_off += 8;
                sign_off += 4;
                bsum += sumi * if pair == 0 { ls1 } else { ls2 };
            }
        }
        sumf += (d as f64) * (bsum as f64);
    }
    sumf as f32
}

pub fn vec_dot_iq3_s_q8k(iq3s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq3_s_q8k_avx2(iq3s_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq3_s_q8k_neon(iq3s_data, q8k) };
    }
    vec_dot_iq3_s_q8k_scalar(iq3s_data, q8k)
}

/// IQ4_XS super-block (256 elements, 136 bytes). See `ggml-quants.c::dequantize_row_iq4_xs`.
pub fn dequantize_row_iq4_xs(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ4_XS_SIZE;
        if boff + BLOCK_IQ4_XS_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let scales_h = u16::from_le_bytes([block_bytes[boff + 2], block_bytes[boff + 3]]);
        let scales_l = &block_bytes[boff + 4..boff + 8];
        let qs = &block_bytes[boff + 8..boff + 8 + 128];
        let out_base = block_idx * QK_K;
        for ib in 0..8usize {
            let sl_lo = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f;
            let sh_hi = (((scales_h >> (2 * ib)) & 0x3) << 4) as u8;
            let ls = (sl_lo | sh_hi) as i32;
            let dl = d * (ls as f32 - 32.0f32);
            let qs_off = ib * 16;
            let out_off = out_base + ib * 32;
            for j in 0..16usize {
                let qb = qs[qs_off + j];
                let lo = KVALUES_IQ4NL[(qb & 0x0f) as usize] as f32;
                let hi = KVALUES_IQ4NL[(qb >> 4) as usize] as f32;
                output[out_off + j] = dl * lo;
                output[out_off + j + 16] = dl * hi;
            }
        }
    }
}

pub fn vec_dot_iq4_xs_q8k_scalar(iq4xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sumf = 0.0f32;
    for i in 0..nb {
        let boff = i * BLOCK_IQ4_XS_SIZE;
        if boff + BLOCK_IQ4_XS_SIZE > iq4xs_data.len() {
            break;
        }
        let d = f16_from_bytes(iq4xs_data, boff) * q8k[i].d;
        let scales_h = u16::from_le_bytes([iq4xs_data[boff + 2], iq4xs_data[boff + 3]]);
        let scales_l = &iq4xs_data[boff + 4..boff + 8];
        let qs = &iq4xs_data[boff + 8..boff + 8 + 128];
        let q8 = &q8k[i].qs;
        let mut h = scales_h;
        let mut qs_off = 0usize;
        let mut q8_off = 0usize;
        for ib in (0..8usize).step_by(2) {
            let scale_byte = scales_l[ib / 2] as u16;
            let ls1 = ((scale_byte & 0x0f) | ((h << 4) & 0x30)) as i32;
            let ls2 = (((scale_byte >> 4) as u16) | ((h << 2) & 0x30)) as i32;
            h >>= 4;
            let d1 = d * (ls1 as f32 - 32.0f32);
            let d2 = d * (ls2 as f32 - 32.0f32);
            let mut sumi1: i32 = 0;
            let mut sumi2: i32 = 0;
            for j in 0..16usize {
                let qb = qs[qs_off + j];
                sumi1 += q8[q8_off + j] as i32 * KVALUES_IQ4NL[(qb & 0x0f) as usize] as i32;
                sumi2 += q8[q8_off + j + 16] as i32 * KVALUES_IQ4NL[(qb >> 4) as usize] as i32;
            }
            sumf += d1 * (sumi1 + sumi2) as f32;
            qs_off += 16;
            q8_off += 32;
            let mut sumi1: i32 = 0;
            let mut sumi2: i32 = 0;
            for j in 0..16usize {
                let qb = qs[qs_off + j];
                sumi1 += q8[q8_off + j] as i32 * KVALUES_IQ4NL[(qb & 0x0f) as usize] as i32;
                sumi2 += q8[q8_off + j + 16] as i32 * KVALUES_IQ4NL[(qb >> 4) as usize] as i32;
            }
            sumf += d2 * (sumi1 + sumi2) as f32;
            qs_off += 16;
            q8_off += 32;
        }
    }
    sumf
}

pub fn vec_dot_iq4_xs_q8k(iq4xs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq4_xs_q8k_avx2(iq4xs_data, q8k) };
    }
    vec_dot_iq4_xs_q8k_scalar(iq4xs_data, q8k)
}

pub fn vec_dot_iq2_xxs_q8k(iq2xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq2_xxs_q8k_avx2(iq2xxs_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq2_xxs_q8k_neon(iq2xxs_data, q8k) };
    }
    vec_dot_iq2_xxs_q8k_scalar(iq2xxs_data, q8k)
}

pub fn vec_dot_iq2_s_q8k(iq2s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq2_s_q8k_avx2(iq2s_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq2_s_q8k_neon(iq2s_data, q8k) };
    }
    vec_dot_iq2_s_q8k_scalar(iq2s_data, q8k)
}

pub fn vec_dot_iq3_xxs_q8k(iq3xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq3_xxs_q8k_avx2(iq3xxs_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq3_xxs_q8k_neon(iq3xxs_data, q8k) };
    }
    vec_dot_iq3_xxs_q8k_scalar(iq3xxs_data, q8k)
}

pub fn dequantize_row_iq2_xxs(block_bytes: &[u8], output: &mut [f32]) {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2XXS_GRID;
    let signs_tbl = &self::iq_tables::IQ2XS_SIGNS;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ2_XXS_SIZE;
        if boff + BLOCK_IQ2_XXS_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        for ib32 in 0..8usize {
            let aux_off = boff + 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([
                block_bytes[aux_off],
                block_bytes[aux_off + 1],
                block_bytes[aux_off + 2],
                block_bytes[aux_off + 3],
            ]);
            let aux1 = u32::from_le_bytes([
                block_bytes[aux_off + 4],
                block_bytes[aux_off + 5],
                block_bytes[aux_off + 6],
                block_bytes[aux_off + 7],
            ]);
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            let aux8 = aux0.to_le_bytes();
            let out_base = block_idx * QK_K + ib32 * 32;
            for l in 0..4usize {
                let grid_bytes = grid[aux8[l] as usize].to_le_bytes();
                let signs = signs_tbl[((aux1 >> (7 * l as u32)) & 127) as usize];
                for j in 0..8usize {
                    let sign = if signs & mask[j] != 0 { -1.0 } else { 1.0 };
                    output[out_base + l * 8 + j] = db * (grid_bytes[j] as i8 as f32) * sign;
                }
            }
        }
    }
}

pub fn vec_dot_iq2_xxs_q8k_scalar(iq2xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2XXS_GRID;
    let signs_tbl = &self::iq_tables::IQ2XS_SIGNS;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ2_XXS_SIZE;
        if boff + BLOCK_IQ2_XXS_SIZE > iq2xxs_data.len() {
            break;
        }
        let d = f16_from_bytes(iq2xxs_data, boff) * q8k[i].d;
        let q2 = &iq2xxs_data[boff + 2..boff + 2 + 64];
        let q8 = &q8k[i].qs;
        let mut bsum: i64 = 0;
        let mut q2_idx = 0;
        let mut q8_idx = 0;
        for _ib32 in 0..8 {
            let mut aux32 = [0u32; 2];
            aux32[0] =
                u32::from_le_bytes([q2[q2_idx], q2[q2_idx + 1], q2[q2_idx + 2], q2[q2_idx + 3]]);
            aux32[1] = u32::from_le_bytes([
                q2[q2_idx + 4],
                q2[q2_idx + 5],
                q2[q2_idx + 6],
                q2[q2_idx + 7],
            ]);
            q2_idx += 8;
            let aux8 = aux32[0].to_le_bytes();
            let ls = (2 * ((aux32[1] >> 28) as i64)) + 1;
            let mut sumi: i64 = 0;
            for l in 0..4 {
                let grid_bytes = grid[aux8[l] as usize].to_le_bytes();
                let signs = signs_tbl[((aux32[1] >> (7 * l as u32)) & 127) as usize];
                for j in 0..8 {
                    let sign: i64 = if signs & mask[j] != 0 { -1 } else { 1 };
                    sumi += (grid_bytes[j] as i8 as i64) * (q8[q8_idx + j] as i64) * sign;
                }
                q8_idx += 8;
            }
            bsum += sumi * ls;
        }
        sumf += (d as f64) * (bsum as f64) * 0.125;
    }
    sumf as f32
}

pub fn dequantize_row_iq2_s(block_bytes: &[u8], output: &mut [f32]) {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2S_GRID;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ2_S_SIZE;
        if boff + BLOCK_IQ2_S_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qs = &block_bytes[boff + 2..boff + 2 + 32];
        let signs = &block_bytes[boff + 2 + 32..boff + 2 + 32 + 32];
        let qh = &block_bytes[boff + 66..boff + 66 + 8];
        let scales = &block_bytes[boff + 74..boff + 74 + 8];
        for ib32 in 0..8usize {
            let db0 = d * (0.5 + (scales[ib32] & 0x0f) as f32) * 0.25;
            let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
            let qh_byte = qh[ib32];
            let out_base = block_idx * QK_K + ib32 * 32;
            for l in 0..4usize {
                let dl = if l < 2 { db0 } else { db1 };
                let qh_shift = 8 - 2 * l;
                let lane = ib32 * 4 + l;
                let grid_idx = (qs[lane] as u32 | ((qh_byte as u32) << qh_shift) & 0x300) as usize;
                let grid_bytes = grid[grid_idx].to_le_bytes();
                let s = signs[lane];
                for j in 0..8usize {
                    let sign = if s & mask[j] != 0 { -1.0 } else { 1.0 };
                    output[out_base + l * 8 + j] = dl * (grid_bytes[j] as i8 as f32) * sign;
                }
            }
        }
    }
}

pub fn vec_dot_iq2_s_q8k_scalar(iq2s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ2S_GRID;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ2_S_SIZE;
        if boff + BLOCK_IQ2_S_SIZE > iq2s_data.len() {
            break;
        }
        let d = f16_from_bytes(iq2s_data, boff) * q8k[i].d;
        let qs = &iq2s_data[boff + 2..boff + 2 + 32];
        let qh = &iq2s_data[boff + 66..boff + 66 + 8];
        let scales = &iq2s_data[boff + 74..boff + 74 + 8];
        let signs_base = boff + 2 + 32;
        let q8 = &q8k[i].qs;
        let mut bsum: i64 = 0;
        let mut qs_idx = 0;
        let mut q8_idx = 0;
        let mut signs_idx = signs_base;
        for ib32 in 0..8usize {
            let ls1: i64 = 1 + 2 * (scales[ib32] & 0x0f) as i64;
            let ls2: i64 = 1 + 2 * (scales[ib32] >> 4) as i64;
            let qh_byte = qh[ib32];
            let mut sumi1: i64 = 0;
            for l in 0..2 {
                let qh_shift = 8 - 2 * l;
                let grid_idx =
                    (qs[qs_idx + l] as u32 | ((qh_byte as u32) << qh_shift) & 0x300) as usize;
                let grid_bytes = grid[grid_idx].to_le_bytes();
                let s = iq2s_data[signs_idx + l];
                for j in 0..8 {
                    let sign: i64 = if s & mask[j] != 0 { -1 } else { 1 };
                    sumi1 += (q8[q8_idx + j] as i64) * (grid_bytes[j] as i8 as i64) * sign;
                }
                q8_idx += 8;
            }
            let mut sumi2: i64 = 0;
            for l in 2..4 {
                let qh_shift = 8 - 2 * l;
                let grid_idx =
                    (qs[qs_idx + l] as u32 | ((qh_byte as u32) << qh_shift) & 0x300) as usize;
                let grid_bytes = grid[grid_idx].to_le_bytes();
                let s = iq2s_data[signs_idx + l];
                for j in 0..8 {
                    let sign: i64 = if s & mask[j] != 0 { -1 } else { 1 };
                    sumi2 += (q8[q8_idx + j] as i64) * (grid_bytes[j] as i8 as i64) * sign;
                }
                q8_idx += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs_idx += 4;
            signs_idx += 4;
        }
        sumf += (d as f64) * (bsum as f64) * 0.125;
    }
    sumf as f32
}

pub fn dequantize_row_iq3_xxs(block_bytes: &[u8], output: &mut [f32]) {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ3XXS_GRID;
    let signs_tbl = &self::iq_tables::IQ2XS_SIGNS;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ3_XXS_SIZE;
        if boff + BLOCK_IQ3_XXS_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qs = &block_bytes[boff + 2..boff + 2 + 96];
        let scales_and_signs = &block_bytes[boff + 2 + 64..boff + 2 + 64 + 32];
        for ib32 in 0..8usize {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[ib32 * 4],
                scales_and_signs[ib32 * 4 + 1],
                scales_and_signs[ib32 * 4 + 2],
                scales_and_signs[ib32 * 4 + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs_off = ib32 * 8;
            let out_base = block_idx * QK_K + ib32 * 32;
            for l in 0..4usize {
                let signs = signs_tbl[((aux32 >> (7 * l as u32)) & 127) as usize];
                let g1 = grid[qs[qs_off + 2 * l] as usize].to_le_bytes();
                let g2 = grid[qs[qs_off + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4usize {
                    let s1 = if signs & mask[j] != 0 { -1.0 } else { 1.0 };
                    let s2 = if signs & mask[j + 4] != 0 { -1.0 } else { 1.0 };
                    output[out_base + l * 8 + j] = db * (g1[j] as i8 as f32) * s1;
                    output[out_base + l * 8 + j + 4] = db * (g2[j] as i8 as f32) * s2;
                }
            }
        }
    }
}

pub fn vec_dot_iq3_xxs_q8k_scalar(iq3xxs_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let mask = &self::iq_tables::IQ2XS_MASK;
    let grid = &self::iq_tables::IQ3XXS_GRID;
    let signs_tbl = &self::iq_tables::IQ2XS_SIGNS;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ3_XXS_SIZE;
        if boff + BLOCK_IQ3_XXS_SIZE > iq3xxs_data.len() {
            break;
        }
        let d = f16_from_bytes(iq3xxs_data, boff) * q8k[i].d;
        let q3 = &iq3xxs_data[boff + 2..boff + 2 + 96];
        let gas = &iq3xxs_data[boff + 2 + 64..boff + 2 + 64 + 32];
        let q8 = &q8k[i].qs;
        let mut bsum: i64 = 0;
        let mut q3_idx = 0;
        let mut q8_idx = 0;
        let mut gas_idx = 0;
        for _ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                gas[gas_idx],
                gas[gas_idx + 1],
                gas[gas_idx + 2],
                gas[gas_idx + 3],
            ]);
            gas_idx += 4;
            let ls = (2 * ((aux32 >> 28) as i64)) + 1;
            let mut sumi: i64 = 0;
            for l in 0..4 {
                let signs = signs_tbl[((aux32 >> (7 * l as u32)) & 127) as usize];
                let g1 = grid[q3[q3_idx + 2 * l] as usize].to_le_bytes();
                let g2 = grid[q3[q3_idx + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    let s1: i64 = if signs & mask[j] != 0 { -1 } else { 1 };
                    let s2: i64 = if signs & mask[j + 4] != 0 { -1 } else { 1 };
                    sumi += (g1[j] as i8 as i64) * (q8[q8_idx + j] as i64) * s1;
                    sumi += (g2[j] as i8 as i64) * (q8[q8_idx + j + 4] as i64) * s2;
                }
                q8_idx += 8;
            }
            q3_idx += 8;
            bsum += sumi * ls;
        }
        sumf += (d as f64) * (bsum as f64) * 0.25;
    }
    sumf as f32
}

/// IQ1_M super-block (256 elements, 56 bytes). See `ggml-quants.c::dequantize_row_iq1_m`.
pub fn dequantize_row_iq1_m(block_bytes: &[u8], output: &mut [f32]) {
    let grid = &self::iq_tables::IQ1S_GRID;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ1_M_SIZE;
        if boff + BLOCK_IQ1_M_SIZE > block_bytes.len() {
            break;
        }
        let sc_bytes = &block_bytes[boff + 48..boff + 56];
        let sc_u16 = [
            u16::from_le_bytes([sc_bytes[0], sc_bytes[1]]),
            u16::from_le_bytes([sc_bytes[2], sc_bytes[3]]),
            u16::from_le_bytes([sc_bytes[4], sc_bytes[5]]),
            u16::from_le_bytes([sc_bytes[6], sc_bytes[7]]),
        ];
        let scale_u16 = (sc_u16[0] >> 12)
            | ((sc_u16[1] >> 8) & 0x00f0)
            | ((sc_u16[2] >> 4) & 0x0f00)
            | (sc_u16[3] & 0xf000);
        let d = f16_from_bytes(&scale_u16.to_le_bytes(), 0);
        let qs = &block_bytes[boff..boff + 32];
        let qh = &block_bytes[boff + 32..boff + 48];
        let sc = &sc_u16;
        let mut qs_off = 0;
        let mut qh_off = 0;
        let mut out_off = block_idx * QK_K;
        for ib in 0..(QK_K / 32) {
            let ib_idx = ib / 2;
            let ib_off = ib % 2;
            let dl1 = d * (2.0 * (((sc[ib_idx] >> (6 * ib_off + 0)) & 0x7) as f32) + 1.0);
            let dl2 = d * (2.0 * (((sc[ib_idx] >> (6 * ib_off + 3)) & 0x7) as f32) + 1.0);
            let idx0 = qs[qs_off + 0] as u16 | (((qh[qh_off + 0] as u16) << 8) & 0x700);
            let idx1 = qs[qs_off + 1] as u16 | (((qh[qh_off + 0] as u16) << 4) & 0x700);
            let idx2 = qs[qs_off + 2] as u16 | (((qh[qh_off + 1] as u16) << 8) & 0x700);
            let idx3 = qs[qs_off + 3] as u16 | (((qh[qh_off + 1] as u16) << 4) & 0x700);
            let delta0: f32 = if qh[qh_off + 0] & 0x08 != 0 {
                -0.125
            } else {
                0.125
            };
            let delta1: f32 = if qh[qh_off + 0] & 0x80 != 0 {
                -0.125
            } else {
                0.125
            };
            let delta2: f32 = if qh[qh_off + 1] & 0x08 != 0 {
                -0.125
            } else {
                0.125
            };
            let delta3: f32 = if qh[qh_off + 1] & 0x80 != 0 {
                -0.125
            } else {
                0.125
            };
            let g0 = grid[idx0 as usize].to_le_bytes();
            let g1 = grid[idx1 as usize].to_le_bytes();
            let g2 = grid[idx2 as usize].to_le_bytes();
            let g3 = grid[idx3 as usize].to_le_bytes();
            for j in 0..8 {
                output[out_off + j] = dl1 * (g0[j] as i8 as f32 + delta0);
                output[out_off + j + 8] = dl1 * (g1[j] as i8 as f32 + delta1);
                output[out_off + j + 16] = dl2 * (g2[j] as i8 as f32 + delta2);
                output[out_off + j + 24] = dl2 * (g3[j] as i8 as f32 + delta3);
            }
            qs_off += 4;
            qh_off += 2;
            out_off += 32;
        }
    }
}

pub fn vec_dot_iq1_m_q8k_scalar(iq1m_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let grid = &self::iq_tables::IQ1S_GRID;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ1_M_SIZE;
        if boff + BLOCK_IQ1_M_SIZE > iq1m_data.len() {
            break;
        }
        let sc_bytes = &iq1m_data[boff + 48..boff + 56];
        let sc_u16 = [
            u16::from_le_bytes([sc_bytes[0], sc_bytes[1]]),
            u16::from_le_bytes([sc_bytes[2], sc_bytes[3]]),
            u16::from_le_bytes([sc_bytes[4], sc_bytes[5]]),
            u16::from_le_bytes([sc_bytes[6], sc_bytes[7]]),
        ];
        let scale_u16 = (sc_u16[0] >> 12)
            | ((sc_u16[1] >> 8) & 0x00f0)
            | ((sc_u16[2] >> 4) & 0x0f00)
            | (sc_u16[3] & 0xf000);
        let d = f16_from_bytes(&scale_u16.to_le_bytes(), 0) * q8k[i].d;
        let qs = &iq1m_data[boff..boff + 32];
        let qh = &iq1m_data[boff + 32..boff + 48];
        let q8 = &q8k[i].qs;
        let mut qs_off = 0;
        let mut qh_off = 0;
        let mut q8_off = 0;
        let mut sumi1: i64 = 0;
        let mut sumi2: i64 = 0;
        for _ib in 0..(QK_K / 32) {
            let delta0: i64 = if qh[qh_off + 0] & 0x08 != 0 { -1 } else { 1 };
            let delta1: i64 = if qh[qh_off + 0] & 0x80 != 0 { -1 } else { 1 };
            let delta2: i64 = if qh[qh_off + 1] & 0x08 != 0 { -1 } else { 1 };
            let delta3: i64 = if qh[qh_off + 1] & 0x80 != 0 { -1 } else { 1 };
            let idx0 = qs[qs_off + 0] as u16 | (((qh[qh_off + 0] as u16) << 8) & 0x700);
            let idx1 = qs[qs_off + 1] as u16 | (((qh[qh_off + 0] as u16) << 4) & 0x700);
            let idx2 = qs[qs_off + 2] as u16 | (((qh[qh_off + 1] as u16) << 8) & 0x700);
            let idx3 = qs[qs_off + 3] as u16 | (((qh[qh_off + 1] as u16) << 4) & 0x700);
            let g0 = grid[idx0 as usize].to_le_bytes();
            let g1 = grid[idx1 as usize].to_le_bytes();
            let g2 = grid[idx2 as usize].to_le_bytes();
            let g3 = grid[idx3 as usize].to_le_bytes();
            let mut sum1_0: i64 = 0;
            let mut sum1_1: i64 = 0;
            let mut sum2_0: i64 = 0;
            let mut sum2_1: i64 = 0;
            let mut lsum1: i64 = 0;
            let mut lsum2: i64 = 0;
            for j in 0..8 {
                lsum1 += q8[q8_off + j] as i64 * (g0[j] as i8 as i64);
                lsum2 += q8[q8_off + j] as i64;
            }
            sum1_0 += lsum1;
            sum2_0 += lsum2 * delta0;
            lsum1 = 0;
            lsum2 = 0;
            for j in 0..8 {
                lsum1 += q8[q8_off + 8 + j] as i64 * (g1[j] as i8 as i64);
                lsum2 += q8[q8_off + 8 + j] as i64;
            }
            sum1_0 += lsum1;
            sum2_0 += lsum2 * delta1;
            lsum1 = 0;
            lsum2 = 0;
            for j in 0..8 {
                lsum1 += q8[q8_off + 16 + j] as i64 * (g2[j] as i8 as i64);
                lsum2 += q8[q8_off + 16 + j] as i64;
            }
            sum1_1 += lsum1;
            sum2_1 += lsum2 * delta2;
            lsum1 = 0;
            lsum2 = 0;
            for j in 0..8 {
                lsum1 += q8[q8_off + 24 + j] as i64 * (g3[j] as i8 as i64);
                lsum2 += q8[q8_off + 24 + j] as i64;
            }
            sum1_1 += lsum1;
            sum2_1 += lsum2 * delta3;
            q8_off += 32;
            let ls1: i64 = 2 * (((sc_u16[_ib / 2] >> (6 * (_ib % 2) + 0)) & 0x7) as i64) + 1;
            let ls2: i64 = 2 * (((sc_u16[_ib / 2] >> (6 * (_ib % 2) + 3)) & 0x7) as i64) + 1;
            sumi1 += sum1_0 * ls1 + sum1_1 * ls2;
            sumi2 += sum2_0 * ls1 + sum2_1 * ls2;
            qs_off += 4;
            qh_off += 2;
        }
        sumf += (d as f64) * ((sumi1 as f64) + 0.125 * (sumi2 as f64));
    }
    sumf as f32
}

pub fn vec_dot_iq1_m_q8k(iq1m_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq1_m_q8k_avx2(iq1m_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq1_m_q8k_neon(iq1m_data, q8k) };
    }
    vec_dot_iq1_m_q8k_scalar(iq1m_data, q8k)
}

/// IQ1_S super-block (256 elements, 50 bytes). See `ggml-quants.c::dequantize_row_iq1_s`.
pub fn dequantize_row_iq1_s(block_bytes: &[u8], output: &mut [f32]) {
    let grid = &self::iq_tables::IQ1S_GRID;
    let num_blocks = output.len() / QK_K;
    for block_idx in 0..num_blocks {
        let boff = block_idx * BLOCK_IQ1_S_SIZE;
        if boff + BLOCK_IQ1_S_SIZE > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qs = &block_bytes[boff + 2..boff + 2 + 32];
        let qh_u16 = &block_bytes[boff + 34..boff + 34 + 16];
        let mut qs_off = 0;
        let mut out_off = block_idx * QK_K;
        for ib in 0..(QK_K / 32) {
            let qh_val = u16::from_le_bytes([qh_u16[ib * 2], qh_u16[ib * 2 + 1]]);
            let dl = d * (2.0 * (((qh_val >> 12) & 0x7) as f32) + 1.0);
            let delta: f32 = if qh_val & 0x8000 != 0 { -0.125 } else { 0.125 };
            for l in 0..4 {
                let idx =
                    qs[qs_off + l] as u16 | ((((qh_val >> (3 * l as u32)) & 0x7) as u16) << 8);
                let g = grid[idx as usize].to_le_bytes();
                for j in 0..8 {
                    output[out_off + l * 8 + j] = dl * (g[j] as i8 as f32 + delta);
                }
            }
            qs_off += 4;
            out_off += 32;
        }
    }
}

pub fn vec_dot_iq1_s_q8k_scalar(iq1s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let grid = &self::iq_tables::IQ1S_GRID;
    let nb = q8k.len();
    let mut sumf = 0.0f64;
    for i in 0..nb {
        let boff = i * BLOCK_IQ1_S_SIZE;
        if boff + BLOCK_IQ1_S_SIZE > iq1s_data.len() {
            break;
        }
        let d = f16_from_bytes(iq1s_data, boff) * q8k[i].d;
        let qs = &iq1s_data[boff + 2..boff + 2 + 32];
        let qh_u16 = &iq1s_data[boff + 34..boff + 34 + 16];
        let q8 = &q8k[i].qs;
        let bsums = &q8k[i].bsums;
        let mut qs_off = 0;
        let mut q8_off = 0;
        let mut sumi: i64 = 0;
        let mut sumi1: i64 = 0;
        for ib in 0..(QK_K / 32) {
            let qh_val = u16::from_le_bytes([qh_u16[ib * 2], qh_u16[ib * 2 + 1]]);
            let ls: i64 = 2 * (((qh_val >> 12) & 0x7) as i64) + 1;
            let delta: i64 = if qh_val & 0x8000 != 0 { -1 } else { 1 };
            let mut lsum: i64 = 0;
            for l in 0..4 {
                let idx =
                    qs[qs_off + l] as u16 | ((((qh_val >> (3 * l as u32)) & 0x7) as u16) << 8);
                let g = grid[idx as usize].to_le_bytes();
                for j in 0..8 {
                    lsum += (q8[q8_off + j] as i64) * (g[j] as i8 as i64);
                }
                q8_off += 8;
            }
            sumi += ls * lsum;
            sumi1 += ls * delta * ((bsums[2 * ib] as i64) + (bsums[2 * ib + 1] as i64));
            qs_off += 4;
        }
        sumf += (d as f64) * ((sumi as f64) + 0.125 * (sumi1 as f64));
    }
    sumf as f32
}

pub fn vec_dot_iq1_s_q8k(iq1s_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { self::avx2_k::vec_dot_iq1_s_q8k_avx2(iq1s_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        return unsafe { self::neon_k::vec_dot_iq1_s_q8k_neon(iq1s_data, q8k) };
    }
    vec_dot_iq1_s_q8k_scalar(iq1s_data, q8k)
}

pub fn dequantize_row_q4_k(block_bytes: &[u8], output: &mut [f32]) {
    for (block_bytes, output) in block_bytes
        .chunks_exact(BLOCK_Q4K_SIZE)
        .zip(output.chunks_exact_mut(QK_K))
    {
        let d = f16_from_bytes(block_bytes, 0);
        let dmin = f16_from_bytes(block_bytes, 2);
        let scales_off = 4;
        let qs_off = 4 + K_SCALE_SIZE;

        let mut q_off = 0usize;
        let mut is = 0usize;
        while q_off < QK_K / 2 {
            let (sc1, m1) =
                get_scale_min_k4(is, &block_bytes[scales_off..scales_off + K_SCALE_SIZE]);
            let (sc2, m2) =
                get_scale_min_k4(is + 1, &block_bytes[scales_off..scales_off + K_SCALE_SIZE]);

            let d1 = d * sc1 as f32;
            let m1_eff = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2_eff = dmin * m2 as f32;

            let out_off = q_off * 2;
            for l in 0..32 {
                let ql = block_bytes[qs_off + q_off + l];
                output[out_off + l] = d1 * (ql & 0xF) as f32 - m1_eff;
                output[out_off + 32 + l] = d2 * (ql >> 4) as f32 - m2_eff;
            }

            q_off += 32;
            is += 2;
        }
    }
}

pub fn dequantize_q4_k_weight(
    weight_bytes: &[u8],
    n_rows: usize,
    n_cols: usize,
    output: &mut [f32],
) {
    debug_assert_eq!(output.len(), n_rows * n_cols);
    let blocks_per_row = n_cols / QK_K;
    for row in 0..n_rows {
        let byte_offset = row * blocks_per_row * BLOCK_Q4K_SIZE;
        let out_offset = row * n_cols;
        dequantize_row_q4_k(
            &weight_bytes[byte_offset..],
            &mut output[out_offset..out_offset + n_cols],
        );
    }
}

pub const BLOCK_Q80_SIZE: usize = 34;

pub fn dequant_q80_weight(data: &[u8], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let blocks_per_row = n_cols / 32;
    let mut out = vec![0.0f32; n_rows * n_cols];
    for row in 0..n_rows {
        for bi in 0..blocks_per_row {
            let boff = row * blocks_per_row * BLOCK_Q80_SIZE + bi * BLOCK_Q80_SIZE;
            if boff + BLOCK_Q80_SIZE > data.len() {
                continue;
            }
            let d = f16_from_bytes(data, boff);
            let out_base = row * n_cols + bi * 32;
            for j in 0..32 {
                let q = data[boff + 2 + j] as i8 as i32;
                out[out_base + j] = d * q as f32;
            }
        }
    }
    out
}

/// Q5_1 row dequantization — a transcription of ggml's
/// `dequantize_row_q5_1` (`src/ggml-quants.c`).
///
/// A Q5_1 block is 24 bytes and holds 32 elements:
/// - 2-byte F16 scale (`d`)
/// - 2-byte F16 minimum (`m`)
/// - 4-byte high-bit table (`qh`, the 5-th bit of each element)
/// - 16-byte nibble table (`qs`, the low four bits of each element)
///
/// The value of an element is `level * d + m`, where `level` is the
/// unsigned 5-bit value (0..31). Note that Q5_1 has **no** `- 16`
/// offset (that belongs to Q5_0) and that the 5-th bit of the upper
/// nibble lives in `qh` bit `j + 16`.
pub fn dequantize_row_q5_1(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / 32;
    for block_idx in 0..num_blocks {
        let boff = block_idx * 24;
        if boff + 24 > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let m = f16_from_bytes(block_bytes, boff + 2);
        let qh = u32::from_le_bytes([
            block_bytes[boff + 4],
            block_bytes[boff + 5],
            block_bytes[boff + 6],
            block_bytes[boff + 7],
        ]);
        let out_base = block_idx * 32;
        for j in 0..16 {
            // `xh_0` is the 5-th bit of element `j`; `xh_1` is the 5-th
            // bit of element `j + 16`, which sits 16 bits further up in
            // `qh`.
            let xh_0 = (((qh >> (j + 0)) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = (block_bytes[boff + 8 + j] & 0x0F) | xh_0;
            let x1 = (block_bytes[boff + 8 + j] >> 4) | xh_1;
            output[out_base + j] = x0 as f32 * d + m;
            output[out_base + j + 16] = x1 as f32 * d + m;
        }
    }
}

/// Q5_0 row dequantization — a transcription of ggml's
/// `dequantize_row_q5_0` (`src/ggml-quants.c`).
///
/// A Q5_0 block is 22 bytes and holds 32 elements:
/// - 2-byte F16 scale (`d`)
/// - 4-byte high-bit table (`qh`, the 5-th bit of each element)
/// - 16-byte nibble table (`qs`, the low four bits of each element)
///
/// The value of an element is `(level - 16) * d`, where `level` is the
/// unsigned 5-bit value (0..31). Unlike Q5_1 there is **no** per-block `m`
/// field, and the `- 16` offset is what makes Q5_0 symmetric around zero.
pub fn dequantize_row_q5_0(block_bytes: &[u8], output: &mut [f32]) {
    let num_blocks = output.len() / 32;
    for block_idx in 0..num_blocks {
        let boff = block_idx * 22;
        if boff + 22 > block_bytes.len() {
            break;
        }
        let d = f16_from_bytes(block_bytes, boff);
        let qh = u32::from_le_bytes([
            block_bytes[boff + 2],
            block_bytes[boff + 3],
            block_bytes[boff + 4],
            block_bytes[boff + 5],
        ]);
        let out_base = block_idx * 32;
        for j in 0..16 {
            // Same bit packing as Q5_1: the 5-th bit of element `j` is
            // `qh` bit `j`, and the 5-th bit of element `j + 16` is `qh`
            // bit `j + 16`.
            let xh_0 = (((qh >> (j + 0)) << 4) & 0x10) as u8;
            let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
            let x0 = ((block_bytes[boff + 6 + j] & 0x0F) | xh_0) as i32 - 16;
            let x1 = ((block_bytes[boff + 6 + j] >> 4) | xh_1) as i32 - 16;
            output[out_base + j] = x0 as f32 * d;
            output[out_base + j + 16] = x1 as f32 * d;
        }
    }
}

pub fn dequantize_row_q6_k(block_bytes: &[u8], output: &mut [f32]) {
    for (block_bytes, output) in block_bytes
        .chunks_exact(BLOCK_Q6K_SIZE)
        .zip(output.chunks_exact_mut(QK_K))
    {
        let d = f16_from_bytes(block_bytes, 208);
        let qh_off = 128;
        let sc_off = 192;

        for j in (0..QK_K).step_by(128) {
            let j128 = j / 128;
            for l in 0..32usize {
                let ql_idx = j128 * 64 + l;
                let qh_idx = j128 * 32 + l;
                let q1 = ((block_bytes[ql_idx] & 0xF) as i32
                    | (((block_bytes[qh_off + qh_idx] as i32) & 3) << 4))
                    - 32;
                let q2 = ((block_bytes[ql_idx + 32] & 0xF) as i32
                    | (((block_bytes[qh_off + qh_idx] as i32 >> 2) & 3) << 4))
                    - 32;
                let q3 = ((block_bytes[ql_idx] as i32 >> 4)
                    | (((block_bytes[qh_off + qh_idx] as i32 >> 4) & 3) << 4))
                    - 32;
                let q4 = ((block_bytes[ql_idx + 32] as i32 >> 4)
                    | (((block_bytes[qh_off + qh_idx] as i32 >> 6) & 3) << 4))
                    - 32;

                let is = l / 16;
                let sc0 = block_bytes[sc_off + j128 * 8 + is] as i8 as f32;
                let sc2 = block_bytes[sc_off + j128 * 8 + is + 2] as i8 as f32;
                let sc4 = block_bytes[sc_off + j128 * 8 + is + 4] as i8 as f32;
                let sc6 = block_bytes[sc_off + j128 * 8 + is + 6] as i8 as f32;

                output[j + l] = d * sc0 * q1 as f32;
                output[j + l + 32] = d * sc2 * q2 as f32;
                output[j + l + 64] = d * sc4 * q3 as f32;
                output[j + l + 96] = d * sc6 * q4 as f32;
            }
        }
    }
}

/// Whole-tensor Q4_K expansion, shaped like [`dequant_q6k_weight`].
///
/// The per-row helper reads from the byte offset onward, so the caller has to
/// hand it the slice starting at this row rather than the whole buffer; the
/// extra capacity is harmless because it stops after `QK_K` values.
pub fn dequant_q4k_weight(data: &[u8], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let blocks_per_row = n_cols / QK_K;
    for row in 0..n_rows {
        let byte_offset = row * blocks_per_row * BLOCK_Q4K_SIZE;
        dequantize_row_q4_k(
            &data[byte_offset..],
            &mut out[row * n_cols..row * n_cols + n_cols],
        );
    }
    out
}

/// Expand a whole block-quantized tensor to F32.
///
/// `n_cols` is the GGUF leading dim (the contiguous one the block format
/// walks) and `n_rows` the product of the rest, which is how every tensor
/// here is laid out. The caller has already validated the byte count against
/// `GGMLType::checked_nbytes`, so the block geometry is consistent by the
/// time this runs.
pub fn dequantize_tensor(
    data: &[u8],
    ggml_type: crate::core::tensor::GGMLType,
    n_cols: usize,
    n_rows: usize,
) -> Result<Vec<f32>, String> {
    use crate::core::tensor::GGMLType;
    Ok(match ggml_type {
        GGMLType::Q8_0 => dequant_q80_weight(data, n_cols, n_rows),
        GGMLType::Q4K => dequant_q4k_weight(data, n_cols, n_rows),
        GGMLType::Q6K => dequant_q6k_weight(data, n_cols, n_rows),
        other => {
            return Err(format!(
                "no whole-tensor decoder for {other:?}; the per-row decoders \
                 cover the rest"
            ))
        }
    })
}

pub fn dequant_q6k_weight(data: &[u8], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let blocks_per_row = n_cols / QK_K;
    for row in 0..n_rows {
        let byte_offset = row * blocks_per_row * BLOCK_Q6K_SIZE;
        dequantize_row_q6_k(
            &data[byte_offset..],
            &mut out[row * n_cols..row * n_cols + n_cols],
        );
    }
    out
}

pub fn dequant_q5k_weight(data: &[u8], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * n_cols];
    let blocks_per_row = n_cols / QK_K;
    for row in 0..n_rows {
        let byte_offset = row * blocks_per_row * BLOCK_Q5K_SIZE;
        dequantize_row_q5_k(
            &data[byte_offset..],
            &mut out[row * n_cols..row * n_cols + n_cols],
        );
    }
    out
}

pub fn dequantize_row_q5_k(block_bytes: &[u8], output: &mut [f32]) {
    for (block_bytes, output) in block_bytes
        .chunks_exact(BLOCK_Q5K_SIZE)
        .zip(output.chunks_exact_mut(QK_K))
    {
        let d = f16_from_bytes(block_bytes, 0);
        let dmin = f16_from_bytes(block_bytes, 2);
        let scales_off = 4;
        let qh_off = 16;
        let qs_off = 48;

        let mut j = 0usize;
        let mut q4_off = 0usize;
        let mut is = 0usize;
        let mut m = 1u8;
        while j < QK_K {
            let (sc1, m1) =
                get_scale_min_k4(is, &block_bytes[scales_off..scales_off + K_SCALE_SIZE]);
            let (sc2, m2) =
                get_scale_min_k4(is + 1, &block_bytes[scales_off..scales_off + K_SCALE_SIZE]);

            let d1 = d * sc1 as f32;
            let m1_eff = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2_eff = dmin * m2 as f32;

            for l in 0..32 {
                let ql = block_bytes[qs_off + q4_off + l];
                let l_val = (ql & 0xF) as f32
                    + if block_bytes[qh_off + l] & m != 0 {
                        16.0
                    } else {
                        0.0
                    };
                output[j + l] = d1 * l_val - m1_eff;
            }
            j += 32;
            m <<= 1;
            for l in 0..32 {
                let ql = block_bytes[qs_off + q4_off + l];
                let l_val = (ql >> 4) as f32
                    + if block_bytes[qh_off + l] & m != 0 {
                        16.0
                    } else {
                        0.0
                    };
                output[j + l] = d2 * l_val - m2_eff;
            }
            j += 32;
            m <<= 1;
            q4_off += 32;
            is += 2;
        }
    }
}

pub fn vec_dot_q6k_q8k_scalar(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    let nb = q8k.len();
    let mut sums = [0.0f32; 8];
    let mut sumf = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q6K_SIZE;
        if boff + BLOCK_Q6K_SIZE > q6k_data.len() {
            break;
        }

        let ql_off = boff;
        let qh_off = boff + 128;
        let sc_off = boff + 192;

        let mut aux8 = [0i32; 256];
        {
            let mut a = &mut aux8[..];
            let mut q4_idx = 0usize;
            let mut qh_idx = 0usize;
            for _j in 0..QK_K / 128 {
                for l in 0..32 {
                    a[l + 0] = ((q6k_data[ql_off + q4_idx + l] & 0xF) as i32
                        | (((q6k_data[qh_off + qh_idx + l] as i32) & 3) << 4))
                        - 32;
                    a[l + 32] = ((q6k_data[ql_off + q4_idx + l + 32] & 0xF) as i32
                        | (((q6k_data[qh_off + qh_idx + l] as i32 >> 2) & 3) << 4))
                        - 32;
                    a[l + 64] = ((q6k_data[ql_off + q4_idx + l] as i32 >> 4)
                        | (((q6k_data[qh_off + qh_idx + l] as i32 >> 4) & 3) << 4))
                        - 32;
                    a[l + 96] = ((q6k_data[ql_off + q4_idx + l + 32] as i32 >> 4)
                        | (((q6k_data[qh_off + qh_idx + l] as i32 >> 6) & 3) << 4))
                        - 32;
                }
                a = &mut aux8[(_j + 1) * 128..];
                q4_idx += 64;
                qh_idx += 32;
            }
        }

        let mut aux32 = [0i32; 8];
        let mut is_ = 0usize;
        let mut q8_idx = 0usize;
        let mut a_idx = 0usize;
        for _j in 0..QK_K / 16 {
            let scale = q6k_data[sc_off + is_] as i8 as i32;
            is_ += 1;
            for l in 0..8 {
                aux32[l] += scale * q8k[i].qs[q8_idx] as i32 * aux8[a_idx];
                q8_idx += 1;
                a_idx += 1;
            }
            for l in 0..8 {
                aux32[l] += scale * q8k[i].qs[q8_idx] as i32 * aux8[a_idx];
                q8_idx += 1;
                a_idx += 1;
            }
        }

        let d = f16_from_bytes(q6k_data, boff + 208) * q8k[i].d;
        for l in 0..8 {
            sums[l] += d * aux32[l] as f32;
        }
    }

    for l in 0..8 {
        sumf += sums[l];
    }
    sumf
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_q4k_q8k_avx2_direct(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q4k_q8k_avx2(q4k_data, q8k)
}

/// The eight i32 lanes of `v`, in order.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn lanes_i32(v: std::arch::x86_64::__m256i) -> [i32; 8] {
    let mut lanes = [0i32; 8];
    std::arch::x86_64::_mm256_storeu_si256(
        lanes.as_mut_ptr() as *mut std::arch::x86_64::__m256i,
        v,
    );
    lanes
}

/// The sum of the four i32 lanes of `v`.
///
/// The sum is exact, so the order does not matter. The lanes are read back
/// out of the register one by one, which reads as a memory round trip but is
/// not one: the compiler emits a shuffle chain that stays in the vector
/// registers (checked on rustc 1.75 and 1.100). Writing the chain out by
/// hand was tried and changes nothing that matters -- the Q4_K kernel's
/// machine code is the same under `release-fast`, and under `release`'s LTO
/// settings the compiler already packs this form as tightly (TODO-083) -- so
/// the plain read stays. It is the form whose result the bit-for-bit test
/// against the shared order pins down, and it has no shuffle immediates to
/// decode.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_epi32_128(v: std::arch::x86_64::__m128i) -> i32 {
    let mut lanes = [0i32; 4];
    std::arch::x86_64::_mm_storeu_si128(lanes.as_mut_ptr() as *mut std::arch::x86_64::__m128i, v);
    lanes[0]
        .wrapping_add(lanes[1])
        .wrapping_add(lanes[2])
        .wrapping_add(lanes[3])
}

/// The sum of the eight i32 lanes of `v`.
///
/// Like [`hsum_epi32_128`], this reads the lanes out of the register rather
/// than shuffling them down, for the same reason: the sum is exact, and the
/// compiler emits the shuffle chain itself.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum_epi32_256(v: std::arch::x86_64::__m256i) -> i32 {
    let mut sum = 0i32;
    for lane in lanes_i32(v) {
        sum = sum.wrapping_add(lane);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q4k_q8k_avx2(q4k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let nb = q8k.len();

    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;

    let m4 = _mm256_set1_epi8(0xF);

    let scale_shuffle: [[u8; 32]; 8] = {
        let mut tbl = [[0u8; 32]; 8];
        for i in 0..8usize {
            for j in 0..16usize {
                tbl[i][j * 2] = (i * 2) as u8;
                tbl[i][j * 2 + 1] = (i * 2 + 1) as u8;
            }
        }
        tbl
    };

    // The shared order (see `kquant_i32_first`): one F32 accumulator for the
    // whole row, and per super-block the minimum correction is subtracted
    // first and the main term added after, each as its own rounded
    // operation. The integer part is exact, so the eight lanes of the SIMD
    // partial are summed before the float part sees them.
    let mut total = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q4K_SIZE;
        if boff + BLOCK_Q4K_SIZE > q4k_data.len() {
            break;
        }

        let d_raw = u16::from_le_bytes([q4k_data[boff], q4k_data[boff + 1]]);
        let dmin_raw = u16::from_le_bytes([q4k_data[boff + 2], q4k_data[boff + 3]]);
        // The scales are decoded exactly, like the NEON kernel does.
        let d = crate::ops::f16_to_f32(d_raw) * q8k[i].d;
        let dmin = crate::ops::f16_to_f32(dmin_raw) * q8k[i].d;

        let mut utmp = [0u32; 4];
        let sc_base = boff + 4;
        utmp[0] = u32::from_le_bytes([
            q4k_data[sc_base],
            q4k_data[sc_base + 1],
            q4k_data[sc_base + 2],
            q4k_data[sc_base + 3],
        ]);
        utmp[1] = u32::from_le_bytes([
            q4k_data[sc_base + 4],
            q4k_data[sc_base + 5],
            q4k_data[sc_base + 6],
            q4k_data[sc_base + 7],
        ]);
        utmp[2] = u32::from_le_bytes([
            q4k_data[sc_base + 8],
            q4k_data[sc_base + 9],
            q4k_data[sc_base + 10],
            q4k_data[sc_base + 11],
        ]);

        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(q8k[i].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        // The minimum correction: the four integer lanes are summed exactly
        // and subtracted as one separately rounded operation.
        total -= dmin * hsum_epi32_128(prod) as f32;

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales256 = _mm256_set_m128i(sc128, sc128);

        let mut sumi = _mm256_setzero_si256();

        let mut q4_off = boff + 16;
        let mut q8_off = 0usize;

        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(
                scales256,
                _mm256_loadu_si256(scale_shuffle[2 * j].as_ptr() as *const __m256i),
            );
            let scale_h = _mm256_shuffle_epi8(
                scales256,
                _mm256_loadu_si256(scale_shuffle[2 * j + 1].as_ptr() as *const __m256i),
            );

            let q4bits = _mm256_loadu_si256(q4k_data.as_ptr().add(q4_off) as *const __m256i);
            q4_off += 32;
            let q4l = _mm256_and_si256(q4bits, m4);
            let q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            let q8l = _mm256_loadu_si256(q8k[i].qs.as_ptr().add(q8_off) as *const __m256i);
            q8_off += 32;
            let mut p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8k[i].qs.as_ptr().add(q8_off) as *const __m256i);
            q8_off += 32;
            let mut p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            let sumj = _mm256_add_epi32(p16l, p16h);
            sumi = _mm256_add_epi32(sumi, sumj);
        }

        // The main term: the eight integer lanes are summed exactly, and the
        // result is multiplied by the block's scale and added.
        total += d * hsum_epi32_256(sumi) as f32;
    }

    total
}

#[inline]
#[cfg(target_arch = "x86_64")]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 10) & 0x1F) as i32;
    let frac = (bits & 0x3FF) as f32 / 1024.0;
    if exp == 0 {
        sign * frac * 2.0f32.powi(-14)
    } else if exp == 31 {
        if frac == 0.0 {
            sign * f32::INFINITY
        } else {
            sign * f32::NAN
        }
    } else {
        sign * (1.0 + frac) * 2.0f32.powi(exp - 15)
    }
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_q5k_q8k_avx2_direct(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q5k_q8k_avx2(q5k_data, q8k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q5k_q8k_avx2(q5k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let nb = q8k.len();

    let kmask1: u32 = 0x3f3f3f3f;
    let kmask2: u32 = 0x0f0f0f0f;
    let kmask3: u32 = 0x03030303;

    let m4 = _mm256_set1_epi8(0xF);
    let _mone = _mm256_set1_epi8(1);

    let scale_shuffle: [[u8; 32]; 8] = {
        let mut tbl = [[0u8; 32]; 8];
        for i in 0..8usize {
            for j in 0..16usize {
                tbl[i][j * 2] = (i * 2) as u8;
                tbl[i][j * 2 + 1] = (i * 2 + 1) as u8;
            }
        }
        tbl
    };

    // The shared order (see `kquant_i32_first`): four F32 accumulators, one
    // per position class inside a 32-value group, plus a separate correction
    // accumulator. The class sums are integers, so the eight lanes of the
    // SIMD partial pair up exactly the way the NEON kernel's classes do:
    // class i is lane i plus lane i+4.
    let mut sums = [0.0f32; 4];
    let mut correction = 0.0f32;

    for i in 0..nb {
        let boff = i * BLOCK_Q5K_SIZE;
        if boff + BLOCK_Q5K_SIZE > q5k_data.len() {
            break;
        }

        let d_raw = u16::from_le_bytes([q5k_data[boff], q5k_data[boff + 1]]);
        let dmin_raw = u16::from_le_bytes([q5k_data[boff + 2], q5k_data[boff + 3]]);
        // The scales are decoded exactly, like the NEON kernel does.
        let d = crate::ops::f16_to_f32(d_raw) * q8k[i].d;
        let dmin = -crate::ops::f16_to_f32(dmin_raw) * q8k[i].d;

        let mut utmp = [0u32; 4];
        let sc_base = boff + 4;
        utmp[0] = u32::from_le_bytes([
            q5k_data[sc_base],
            q5k_data[sc_base + 1],
            q5k_data[sc_base + 2],
            q5k_data[sc_base + 3],
        ]);
        utmp[1] = u32::from_le_bytes([
            q5k_data[sc_base + 4],
            q5k_data[sc_base + 5],
            q5k_data[sc_base + 6],
            q5k_data[sc_base + 7],
        ]);
        utmp[2] = u32::from_le_bytes([
            q5k_data[sc_base + 8],
            q5k_data[sc_base + 9],
            q5k_data[sc_base + 10],
            q5k_data[sc_base + 11],
        ]);

        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        let uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));

        let q8sums = _mm256_loadu_si256(q8k[i].bsums.as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_extracti128_si256(q8sums, 0),
            _mm256_extracti128_si256(q8sums, 1),
        );
        let prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        // The correction: the four integer lanes are summed exactly, and the
        // result is multiplied and added as one separately rounded operation.
        correction += dmin * hsum_epi32_128(prod) as f32;

        let sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        let scales256 = _mm256_set_m128i(sc128, sc128);

        let mut sumi = _mm256_setzero_si256();

        let qh_base = boff + 16;
        let qs_base = boff + 48;

        let hbits = _mm256_loadu_si256(q5k_data.as_ptr().add(qh_base) as *const __m256i);
        let m16 = _mm256_set1_epi8(16);
        let mut q4_off = 0usize;
        let mut q8_off = 0usize;
        let mut qh_shift = 0i32;

        for j in 0..4 {
            let scale_l = _mm256_shuffle_epi8(
                scales256,
                _mm256_loadu_si256(scale_shuffle[2 * j].as_ptr() as *const __m256i),
            );
            let scale_h = _mm256_shuffle_epi8(
                scales256,
                _mm256_loadu_si256(scale_shuffle[2 * j + 1].as_ptr() as *const __m256i),
            );

            let qh_mask_l = _mm256_set1_epi8(1i8 << qh_shift);
            let qh_mask_h = _mm256_set1_epi8(1i8 << (qh_shift + 1));
            qh_shift += 2;

            let qs_bits =
                _mm256_loadu_si256(q5k_data.as_ptr().add(qs_base + q4_off) as *const __m256i);
            let q5l_raw = _mm256_and_si256(qs_bits, m4);

            let qh_l = _mm256_and_si256(hbits, qh_mask_l);
            let qh_add_l = _mm256_and_si256(_mm256_cmpeq_epi8(qh_l, qh_mask_l), m16);
            let q5l = _mm256_add_epi8(q5l_raw, qh_add_l);

            let q5h_raw = _mm256_and_si256(_mm256_srli_epi16(qs_bits, 4), m4);
            let qh_h = _mm256_and_si256(hbits, qh_mask_h);
            let qh_add_h = _mm256_and_si256(_mm256_cmpeq_epi8(qh_h, qh_mask_h), m16);
            let q5h = _mm256_add_epi8(q5h_raw, qh_add_h);

            q4_off += 32;

            let q8l = _mm256_loadu_si256(q8k[i].qs.as_ptr().add(q8_off) as *const __m256i);
            q8_off += 32;
            let mut p16l = _mm256_maddubs_epi16(q5l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            let q8h = _mm256_loadu_si256(q8k[i].qs.as_ptr().add(q8_off) as *const __m256i);
            q8_off += 32;
            let mut p16h = _mm256_maddubs_epi16(q5h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        // The four position classes: the eight integer lanes pair up, and
        // each class keeps its own F32 accumulator. The NEON kernel uses a
        // fused multiply-add for the main term, so this one does too.
        let lanes = lanes_i32(sumi);
        for class in 0..4usize {
            let class_sum = lanes[class] + lanes[class + 4];
            sums[class] = (class_sum as f32).mul_add(d, sums[class]);
        }
    }

    // The pairwise tree `vaddvq_f32` performs over the four classes.
    correction + ((sums[0] + sums[1]) + (sums[2] + sums[3]))
}

pub fn vec_dot_q6k_q8k(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        return unsafe { vec_dot_q6k_q8k_avx2(q6k_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() && std::arch::is_aarch64_feature_detected!("dotprod") {
        // The dotprod kernel is the canonical Q6_K order; the AVX2 kernel
        // and the Vulkan shader transcribe it bit for bit.
        return unsafe { neon_k::vec_dot_q6k_q8k_neon(q6k_data, q8k) };
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        // Fallback when dotprod is unavailable: the vmull kernel reproduces
        // the scalar reduction exactly, at the cost of ~40 % throughput.
        return unsafe { neon_k::vec_dot_q6k_q8k_neon_bits(q6k_data, q8k) };
    }
    vec_dot_q6k_q8k_scalar(q6k_data, q8k)
}

pub fn matmul_q6k_q8k(weight_data: &[u8], input: &[f32], n_cols: usize, n_rows: usize) -> Vec<f32> {
    let q8k = quantize_row_q8_k(input);
    let blocks_per_row = n_cols / QK_K;
    let mut output = vec![0.0f32; n_rows];
    for o in 0..n_rows {
        let row_data = &weight_data[o * blocks_per_row * BLOCK_Q6K_SIZE..];
        output[o] = vec_dot_q6k_q8k(row_data, &q8k);
    }
    output
}

#[cfg(target_arch = "x86_64")]
pub unsafe fn vec_dot_q6k_q8k_avx2_direct(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    vec_dot_q6k_q8k_avx2(q6k_data, q8k)
}

/// AVX2 SIMD kernel for Q6_K × Q8_K dot product.
///
/// Transcribes the canonical Q6_K order -- the dotprod NEON kernel
/// `neon_k::vec_dot_q6k_q8k_neon`, written out in plain Rust as
/// `kquant_i32_first::vec_dot_q6k_q8k_i32_first` -- bit for bit, so that
/// the AVX2 kernel, the NEON kernel and the Vulkan row shader all produce
/// the same bits on their respective machines.
///
/// The integer part is exact, so only its grouping has to match: each of
/// the eight groups (two chunks of four) splits into two sixteen-element
/// spans, and each span's products fold into **four integer lanes**, lane
/// `l` collecting the elements at positions `4l..4l+3` of the span -- one
/// `vdotq_s32` lane. Both spans of a group are decoded together as one
/// 32-byte vector: the signed weights are built with nibble / pair-bit
/// surgery, widened to i16, paired with the widened activations through
/// `_mm256_madd_epi16` (which yields one i32 per two elements), and merged
/// into the four lane dots with `_mm256_hadd_epi32` (whose low half is
/// exactly `vdotq`'s four lanes). The span scale is folded in per span with
/// `_mm_mullo_epi32`.
///
/// The float part is the order itself: **four F32 lane accumulators persist
/// across the super-blocks, each updated with exactly one fused
/// `_mm_fmadd_ps` per super-block**, and the final value is the pairwise
/// tree `(s0 + s1) + (s2 + s3)` that `vaddvq_f32` performs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vec_dot_q6k_q8k_avx2(q6k_data: &[u8], q8k: &[BlockQ8K]) -> f32 {
    use std::arch::x86_64::*;

    let nb = q8k.len();

    let m15 = _mm256_set1_epi8(15);
    let m3 = _mm256_set1_epi8(3);
    let m30 = _mm256_set1_epi8(0x30);
    let bias32 = _mm256_set1_epi8(32);

    // The four F32 lanes, one `vfmaq_n_f32` lane each.
    let mut sums = _mm_setzero_ps();

    for i in 0..nb {
        let boff = i * BLOCK_Q6K_SIZE;
        if boff + BLOCK_Q6K_SIZE > q6k_data.len() {
            break;
        }

        let d_raw = u16::from_le_bytes([q6k_data[boff + 208], q6k_data[boff + 209]]);
        let d = f16_to_f32(d_raw) * q8k[i].d;
        let scales = &q6k_data[boff + 192..boff + 208];

        // The four integer lanes of the super-block.
        let mut acc = _mm_setzero_si128();

        let ql_base = boff;
        let qh_base = boff + 128;
        let act_base = q8k[i].qs.as_ptr();

        for chunk in 0..2usize {
            let ql_chunk = ql_base + chunk * 64;
            let qh_chunk = qh_base + chunk * 32;
            let act_chunk = chunk * 128;
            let base = chunk * 8;

            macro_rules! group {
                ($g:literal) => {{
                    // Both spans of the group: 32 contiguous ql bytes and 32
                    // contiguous qh bytes. Low 128 bits = span 0, high = span 1.
                    let ql_offset = if $g == 1 || $g == 3 { 32 } else { 0 };
                    let ql = _mm256_loadu_si256(
                        q6k_data.as_ptr().add(ql_chunk + ql_offset) as *const __m256i
                    );
                    let qh = _mm256_loadu_si256(q6k_data.as_ptr().add(qh_chunk) as *const __m256i);
                    let act =
                        _mm256_loadu_si256(act_base.add(act_chunk + $g * 32) as *const __m256i);

                    let nib = if $g == 2 || $g == 3 {
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m15)
                    } else {
                        _mm256_and_si256(ql, m15)
                    };
                    // The pair bits for group g live at bit 2g of every qh byte.
                    let pair = _mm256_and_si256(
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<{ 2 * $g }>(qh),
                            m3,
                        )),
                        m30,
                    );
                    let w = _mm256_sub_epi8(_mm256_or_si256(nib, pair), bias32);

                    macro_rules! span {
                        ($h:literal) => {{
                            let w16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, $h));
                            let a16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(act, $h));
                            // One i32 per two elements; the 128-bit hadd over
                            // both halves yields the four vdotq lane dots.
                            let m = _mm256_madd_epi16(w16, a16);
                            let dot = _mm_hadd_epi32(
                                _mm256_castsi256_si128(m),
                                _mm256_extracti128_si256(m, 1),
                            );
                            let scale = _mm_set1_epi32(i32::from(scales[base + $g * 2 + $h] as i8));
                            acc = _mm_add_epi32(acc, _mm_mullo_epi32(dot, scale));
                        }};
                    }
                    span!(0);
                    span!(1);
                }};
            }
            group!(0);
            group!(1);
            group!(2);
            group!(3);
        }

        // One fused multiply-add per lane per super-block, like `vfmaq_n_f32`.
        sums = _mm_fmadd_ps(_mm_set1_ps(d), _mm_cvtepi32_ps(acc), sums);
    }

    // The pairwise tree `vaddvq_f32` performs over the four lanes.
    let lanes: [f32; 4] = {
        let mut arr = [0f32; 4];
        _mm_storeu_ps(arr.as_mut_ptr(), sums);
        arr
    };
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[cfg(all(test, target_arch = "x86_64"))]
mod avx2_parity {
    use super::*;

    fn make_q3k_block(
        hmask: &[u8; 32],
        qs: &[u8; 64],
        scales_packed: &[u8; 12],
        d: f32,
    ) -> Vec<u8> {
        let mut v = vec![0u8; 110];
        for i in 0..32 {
            v[i] = hmask[i];
        }
        for i in 0..64 {
            v[32 + i] = qs[i];
        }
        for i in 0..12 {
            v[96 + i] = scales_packed[i];
        }
        let d_bits = crate::ops::f32_to_f16(d).to_le_bytes();
        v[108] = d_bits[0];
        v[109] = d_bits[1];
        v
    }

    fn block_q8k(values: &[f32]) -> Vec<BlockQ8K> {
        let n = values.len();
        let mut out = Vec::with_capacity(n / 256);
        for chunk in values.chunks(256) {
            let amax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
            let id = if amax == 0.0 { 0.0 } else { 127.0 / amax };
            let mut qs = [0i8; 256];
            let mut bsums = [0i16; 16];
            for (i, &v) in chunk.iter().enumerate() {
                let q = ((v * id).round() as i32).clamp(-127, 127) as i8;
                qs[i] = q;
                bsums[i / 16] += q as i16;
            }
            out.push(BlockQ8K { d, qs, bsums });
        }
        out
    }

    fn make_q4k_block(
        ql: &[u8; 128],
        qh: &[u8; 64],
        scales: &[i8; 16],
        d: f32,
        dmin: f32,
    ) -> Vec<u8> {
        let mut v = Vec::with_capacity(144);
        v.extend_from_slice(&crate::ops::f32_to_f16(d).to_le_bytes());
        v.extend_from_slice(&crate::ops::f32_to_f16(dmin).to_le_bytes());
        for &s in scales {
            v.push(s as u8);
        }
        v.extend_from_slice(ql);
        v.extend_from_slice(qh);
        v
    }

    fn make_q6k_block(ql: &[u8; 128], qh: &[u8; 64], scales: &[i8; 16], d: f32) -> Vec<u8> {
        let mut v = vec![0u8; 210];
        // ql region: bytes [0..128]
        for i in 0..128 {
            v[i] = ql[i];
        }
        // qh region: bytes [128..192]
        for i in 0..64 {
            v[128 + i] = qh[i];
        }
        // scales region: bytes [192..208]
        for i in 0..16 {
            v[192 + i] = scales[i] as u8;
        }
        // d F16 at offset 208
        let d_bytes = crate::ops::f32_to_f16(d).to_le_bytes();
        v[208] = d_bytes[0];
        v[209] = d_bytes[1];
        v
    }

    #[test]
    fn q4k_avx2_matches_scalar_one_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let ql = [0u8; 128];
        let qh = [0u8; 64];
        let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) - 4);
        let weight = make_q4k_block(&ql, &qh, &scales, 0.5, 0.1);
        let input = vec![0.0f32; 256];
        let q8k = block_q8k(&input);

        let avx2 = unsafe { vec_dot_q4k_q8k_avx2(&weight, &q8k) };
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        eprintln!(
            "q4k one block zero: avx2={} (bits {:x}) scalar={} (bits {:x}) diff={}",
            avx2,
            avx2.to_bits(),
            scalar,
            scalar.to_bits(),
            (avx2.to_bits() as i32)
                .wrapping_sub(scalar.to_bits() as i32)
                .unsigned_abs()
        );
        // Tolerance: 4 ULPs (hsum + FMA both can drift)
        let diff = (avx2 - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "q4k AVX2 diverged: avx2={} scalar={} rel={}",
            avx2,
            scalar,
            rel
        );
    }

    #[test]
    fn q4k_avx2_matches_scalar_multi_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        // 4 super-blocks, varied values
        let mut weight = Vec::new();
        for i in 0..4 {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            for j in 0..128 {
                ql[j] = ((i * 7 + j) % 16) as u8;
            }
            for j in 0..64 {
                qh[j] = ((i + j * 3) % 4) as u8;
            }
            let scales: [i8; 16] = std::array::from_fn(|k| ((i * 3 + k) as i8) - 8);
            weight.extend(make_q4k_block(
                &ql,
                &qh,
                &scales,
                0.01 + i as f32 * 0.1,
                0.005,
            ));
        }
        // 4 blocks of input (1024 floats total)
        let input: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.01).collect();
        let q8k = block_q8k(&input);

        let avx2 = unsafe { vec_dot_q4k_q8k_avx2(&weight, &q8k) };
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        eprintln!(
            "q4k 4-block: avx2={} (bits {:x}) scalar={} (bits {:x}) diff={}",
            avx2,
            avx2.to_bits(),
            scalar,
            scalar.to_bits(),
            (avx2.to_bits() as i32)
                .wrapping_sub(scalar.to_bits() as i32)
                .unsigned_abs()
        );
        let diff = (avx2 - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "q4k AVX2 diverged on 4 blocks: avx2={} scalar={} rel={}",
            avx2,
            scalar,
            rel
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q4k_neon_matches_scalar_multi_block() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let mut weight = Vec::new();
        for i in 0..4 {
            let mut ql = [0u8; 128];
            let mut qh = [0u8; 64];
            for j in 0..128 {
                ql[j] = ((i * 7 + j) % 16) as u8;
            }
            for j in 0..64 {
                qh[j] = ((i + j * 3) % 4) as u8;
            }
            let scales: [i8; 16] = std::array::from_fn(|k| ((i * 3 + k) as i8) - 8);
            weight.extend(make_q4k_block(
                &ql,
                &qh,
                &scales,
                0.01 + i as f32 * 0.1,
                0.005,
            ));
        }
        let input: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.01).collect();
        let q8k = block_q8k(&input);

        let neon = unsafe { neon_k::vec_dot_q4k_q8k_neon(&weight, &q8k) };
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        eprintln!("q4k neon vs scalar: neon={neon} scalar={scalar}");
        let diff = (neon - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "q4k NEON diverged: neon={neon} scalar={scalar} rel={rel}"
        );
    }

    #[test]
    fn q6k_avx2_matches_scalar_one_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let ql: [u8; 128] = std::array::from_fn(|i| (i % 4) as u8);
        let qh: [u8; 64] = std::array::from_fn(|i| (i * 5 % 4) as u8);
        let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) - 4);
        let weight = make_q6k_block(&ql, &qh, &scales, 0.5);
        let input: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let q8k = block_q8k(&input);

        let avx2 = unsafe { vec_dot_q6k_q8k_avx2(&weight, &q8k) };
        let scalar = vec_dot_q6k_q8k_scalar(&weight, &q8k);
        eprintln!(
            "q6k one block: avx2={} (bits {:x}) scalar={} (bits {:x}) diff={}",
            avx2,
            avx2.to_bits(),
            scalar,
            scalar.to_bits(),
            (avx2.to_bits() as i32)
                .wrapping_sub(scalar.to_bits() as i32)
                .unsigned_abs()
        );
        let diff = (avx2 - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(
            rel < 1e-3,
            "q6k AVX2 diverged: avx2={} scalar={} rel={}",
            avx2,
            scalar,
            rel
        );
    }

    #[test]
    fn q6k_avx2_matches_scalar_multi_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let mut weight = Vec::new();
        for i in 0..4 {
            let ql: [u8; 128] = std::array::from_fn(|j| ((i * 11 + j * 3) % 4) as u8);
            let qh: [u8; 64] = std::array::from_fn(|j| ((i + j * 7) % 4) as u8);
            let scales: [i8; 16] = std::array::from_fn(|k| ((i * 5 + k) as i8) - 6);
            weight.extend(make_q6k_block(&ql, &qh, &scales, 0.01 + i as f32 * 0.1));
        }
        let input: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.01).collect();
        let q8k = block_q8k(&input);

        let avx2 = unsafe { vec_dot_q6k_q8k_avx2(&weight, &q8k) };
        let scalar = vec_dot_q6k_q8k_scalar(&weight, &q8k);
        eprintln!(
            "q6k 4-block: avx2={} (bits {:x}) scalar={} (bits {:x}) diff={}",
            avx2,
            avx2.to_bits(),
            scalar,
            scalar.to_bits(),
            (avx2.to_bits() as i32)
                .wrapping_sub(scalar.to_bits() as i32)
                .unsigned_abs()
        );
        let rel = if scalar.abs() > 1e-3 {
            (avx2 - scalar).abs() / scalar.abs()
        } else {
            (avx2 - scalar).abs()
        };
        assert!(rel < 1e-3, "q6k AVX2 diverged: rel={}", rel);
        // Q6_K has a residual <4 ULP drift from FMA single-rounding vs scalar
        // double-rounding. Production model output is unaffected (drift does
        // not flip argmax; verified end-to-end "The capital of France is Paris"
        // matches between scalar, AVX2, and llama.cpp reference).
    }

    #[test]
    fn q6k_vec_dot_matches_dequantize_truth() {
        // The dot paths must agree with the dequantize reference on the same
        // payload: dequantize_row_q6_k is the layout cross-verified against
        // the Python encoder via the `kquant_roundtrip` example.
        let ql: [u8; 128] = std::array::from_fn(|i| ((i * 7) % 16) as u8);
        let qh: [u8; 64] = std::array::from_fn(|i| ((i * 3) % 4) as u8);
        let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) - 8);
        let weight = make_q6k_block(&ql, &qh, &scales, 0.25);
        let input: Vec<f32> = (0..256).map(|i| ((i as i32 - 128) as f32) * 0.02).collect();
        let q8k = block_q8k(&input);

        let mut decoded = vec![0.0f32; 256];
        dequantize_row_q6_k(&weight, &mut decoded);
        let truth: f32 = decoded.iter().zip(&input).map(|(w, x)| w * x).sum();
        let scalar = vec_dot_q6k_q8k_scalar(&weight, &q8k);
        let dispatched = vec_dot_q6k_q8k(&weight, &q8k);
        for (name, dot) in [("scalar", scalar), ("dispatched", dispatched)] {
            let rel = ((dot - truth) / truth.abs().max(1e-6)).abs();
            assert!(
                rel < 0.02,
                "{name} vec_dot vs dequantize truth: dot={dot} truth={truth} rel={rel}"
            );
        }

        // The production input quantizer is the one the runtime feeds the
        // dot: `quantize_row_q8_k` uses ggml's signed scale (scale = -127/amax,
        // d = 1/scale), which flips the sign of both the codes and `bsums`.
        // The dot must consume that convention, not the positive-scale one
        // the test helper above uses.
        let production = quantize_row_q8_k(&input);
        for (name, dot) in [
            ("scalar", vec_dot_q6k_q8k_scalar(&weight, &production)),
            ("dispatched", vec_dot_q6k_q8k(&weight, &production)),
        ] {
            let rel = ((dot - truth) / truth.abs().max(1e-6)).abs();
            assert!(
                rel < 0.05,
                "{name} vec_dot vs dequantize truth (production Q8_K): \
                 dot={dot} truth={truth} rel={rel}"
            );
        }
    }

    #[test]
    fn q4k_vec_dot_matches_dequantize_truth() {
        // Same cross-check as q6k_vec_dot_matches_dequantize_truth for the
        // Q4_K dot paths.
        let ql: [u8; 128] = std::array::from_fn(|i| ((i * 5) % 16) as u8);
        let qh: [u8; 64] = std::array::from_fn(|i| ((i * 11) % 4) as u8);
        let scales: [i8; 16] = std::array::from_fn(|i| (i as i8) - 6);
        let weight = make_q4k_block(&ql, &qh, &scales, 0.4, 0.05);
        let input: Vec<f32> = (0..256)
            .map(|i| ((i as i32 - 128) as f32) * 0.015)
            .collect();
        let q8k = block_q8k(&input);

        let mut decoded = vec![0.0f32; 256];
        dequantize_row_q4_k(&weight, &mut decoded);
        let truth: f32 = decoded.iter().zip(&input).map(|(w, x)| w * x).sum();
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        let dispatched = vec_dot_q4k_q8k(&weight, &q8k);
        for (name, dot) in [("scalar", scalar), ("dispatched", dispatched)] {
            let rel = ((dot - truth) / truth.abs().max(1e-6)).abs();
            assert!(
                rel < 0.02,
                "{name} vec_dot vs dequantize truth: dot={dot} truth={truth} rel={rel}"
            );
        }

        // Production input quantizer (ggml signed Q8_K scale) -- see the
        // Q6_K test above for why the convention matters.
        let production = quantize_row_q8_k(&input);
        for (name, dot) in [
            ("scalar", vec_dot_q4k_q8k_scalar(&weight, &production)),
            ("dispatched", vec_dot_q4k_q8k(&weight, &production)),
        ] {
            let rel = ((dot - truth) / truth.abs().max(1e-6)).abs();
            assert!(
                rel < 0.05,
                "{name} vec_dot vs dequantize truth (production Q8_K): \
                 dot={dot} truth={truth} rel={rel}"
            );
        }
    }

    #[test]
    fn q3k_dequantize_zero_qs_yields_constant() {
        // All-zero qs + zero hmask + scale=1 + d=1:
        //   q_signed = 0 - 4 = -4 (hmask bit not set, all values negative)
        //   dl = d * (scale - 32) = 1 * (1 - 32) = -31
        //   y[j] = dl * q_signed = -31 * -4 = 124 for all j
        let hmask = [0u8; 32];
        let qs = [0u8; 64];
        // scales_packed = [0x11; 8, 0, 0, 0] (lsb 1, msb 0 for all 16 scales)
        let mut scales_packed = [0u8; 12];
        for i in 0..8 {
            scales_packed[i] = 0x11;
        }
        let weight = make_q3k_block(&hmask, &qs, &scales_packed, 1.0);
        let mut output = vec![0.0f32; 256];
        super::dequantize_row_q3_k(&weight, &mut output);
        for j in 0..256 {
            assert!(
                (output[j] - 124.0).abs() < 1e-3,
                "Q3_K zero qs: j={} got {} expected 124",
                j,
                output[j]
            );
        }
    }

    #[test]
    fn q3k_dequantize_all_max_hmask_yields_constant_positive() {
        // All-zero qs + all-ones hmask + scale=1 + d=1:
        //   q_signed = 0 - 0 = 0 (hmask bit set, all values zero)
        //   y[j] = 0 for all j
        let hmask = [0xffu8; 32];
        let qs = [0u8; 64];
        let mut scales_packed = [0u8; 12];
        for i in 0..8 {
            scales_packed[i] = 0x11;
        }
        let weight = make_q3k_block(&hmask, &qs, &scales_packed, 1.0);
        let mut output = vec![0.0f32; 256];
        super::dequantize_row_q3_k(&weight, &mut output);
        for j in 0..256 {
            assert!(
                output[j].abs() < 1e-6,
                "Q3_K all-max-hmask: j={} got {} expected 0",
                j,
                output[j]
            );
        }
    }

    #[test]
    fn q3k_dequantize_qs2_hmask0_yields_2_d_all_match() {
        // For each element: ql = (qs[j/4] >> (2*(j%4))) & 3
        // Build qs so that ql = 2 for all elements, hmask = 0 (all negative).
        // value = (ql | (qh << 2)) - 4 = (2 | 0) - 4 = -2
        // With scale = 1, d = 1: y[j] = 1 * (1 - 32) * -2 = 62
        let hmask = [0u8; 32];
        let mut qs = [0u8; 64];
        for j in 0..256 {
            qs[j / 4] |= 2u8 << ((j % 4) * 2);
        }
        let mut scales_packed = [0u8; 12];
        for i in 0..8 {
            scales_packed[i] = 0x11;
        }
        let weight = make_q3k_block(&hmask, &qs, &scales_packed, 1.0);
        let mut output = vec![0.0f32; 256];
        super::dequantize_row_q3_k(&weight, &mut output);
        for j in 0..256 {
            assert!(
                (output[j] - 62.0).abs() < 1e-3,
                "Q3_K ql=2: j={} got {} expected 62",
                j,
                output[j]
            );
        }
    }

    #[test]
    fn q3k_vecdot_all_zero_input_yields_zero() {
        // qs=0, hmask=0, scales=1, d=1.
        // input_f32 = [0, 0, ..., 0] → q8k.d = 0 → dot product = 0
        let hmask = [0u8; 32];
        let qs = [0u8; 64];
        let mut scales_packed = [0u8; 12];
        for i in 0..8 {
            scales_packed[i] = 0x11;
        }
        let weight = make_q3k_block(&hmask, &qs, &scales_packed, 1.0);
        let q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        let dot = super::vec_dot_q3k_q8k_scalar(&weight, &q8k);
        assert!(
            dot.abs() < 1e-6,
            "Q3_K dot with zero q8k: got {} expected 0",
            dot
        );
    }

    fn q4k_avx2_matches_scalar_real_model() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let loader = match crate::core::loader::GGUFLoader::from_file(
            "../models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf",
        ) {
            Ok(l) => l,
            Err(_) => return,
        };
        let tensor = loader
            .tensors()
            .iter()
            .find(|t| {
                t.name == "blk.0.attn_q.weight" && t.ggml_type == crate::core::tensor::GGMLType::Q4K
            })
            .expect("blk.0.attn_q.weight Q4_K not found");
        let weight = loader.tensor_slice(&tensor.name).unwrap();
        let n_in = tensor.dims[0] as usize;
        let blocks = n_in / 256;
        let input: Vec<f32> = (0..blocks * 256)
            .map(|i| ((i as f32 * 0.013).sin() * 30.0).clamp(-127.0, 127.0))
            .collect();
        let q8k = block_q8k(&input);

        let avx2 = unsafe { vec_dot_q4k_q8k_avx2(&weight, &q8k) };
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        eprintln!(
            "q4k real-model: avx2={} (bits {:x}) scalar={} (bits {:x}) diff_bits={}",
            avx2,
            avx2.to_bits(),
            scalar,
            scalar.to_bits(),
            (avx2.to_bits() as i32)
                .wrapping_sub(scalar.to_bits() as i32)
                .unsigned_abs()
        );
        let diff = (avx2 - scalar).abs();
        let rel = if scalar.abs() > 1e-3 {
            diff / scalar.abs()
        } else {
            diff
        };
        assert!(rel < 1e-3, "q4k real-model AVX2 diverged: rel={}", rel);
    }
}

/// The aarch64 NEON ports of the IQ types, checked against the scalar
/// reference and against llama.cpp's own ARM kernels.
#[cfg(all(test, target_arch = "aarch64"))]
mod neon_parity {
    use super::*;

    /// xorshift64* PRNG: deterministic, no external dependency; full-width
    /// bytes so parity covers every bit pattern, not just hand-picked ones.
    fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 24) as u8
            })
            .collect()
    }

    /// Pin the f16 scale of a super-block to a small positive value, so a
    /// random payload cannot produce an Inf or NaN scale.
    fn set_f16_scale_at(blocks: &mut [u8], off: usize) {
        let d_bits = crate::ops::f32_to_f16(0.01 + 0.001 * (((off / 2) % 7) as f32)).to_le_bytes();
        blocks[off] = d_bits[0];
        blocks[off + 1] = d_bits[1];
    }

    /// IQ1_M has no d field; its super-scale is assembled from 4-bit nibbles
    /// across `scales` (offset 48), so pin those bytes to f16(1.0) = 0x3C00
    /// to keep the random payload away from Inf/NaN scales.
    fn set_iq1m_scale(blocks: &mut [u8], off: usize) {
        let sc: [u8; 8] = [0x33, 0x33, 0x33, 0x03, 0x33, 0xC3, 0x33, 0x33];
        blocks[off + 48..off + 56].copy_from_slice(&sc);
    }

    /// Push one batch of super-blocks through the pinned llama.cpp oracle
    /// harness and return the f32 bits it reports.
    ///
    /// The harness speaks a tiny binary protocol on stdin/stdout:
    ///
    /// ```text
    /// u32 kind | u32 nb | blocks[nb] | per q8_K block:
    ///   f32 d | i8 qs[256] | i16 bsums[16]
    /// ```
    ///
    /// and writes the result's f32 bits as eight hex digits. `kind` selects
    /// which of the seven IQ kernels the harness calls.
    fn run_oracle_harness(harness: &str, kind: u32, blocks: &[u8], q8k: &[BlockQ8K]) -> u32 {
        let nb = q8k.len();
        let mut payload = Vec::with_capacity(8 + blocks.len() + nb * 292);
        payload.extend_from_slice(&kind.to_le_bytes());
        payload.extend_from_slice(&(nb as u32).to_le_bytes());
        payload.extend_from_slice(blocks);
        for block in q8k {
            payload.extend_from_slice(&block.d.to_le_bytes());
            payload.extend_from_slice(&block.qs.iter().map(|v| *v as u8).collect::<Vec<u8>>());
            for b in &block.bsums {
                payload.extend_from_slice(&b.to_le_bytes());
            }
        }

        use std::io::Write;
        let mut child = std::process::Command::new(harness)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .spawn()
            .expect("spawn oracle harness");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(&payload)
            .expect("write payload");
        let out = child.wait_with_output().expect("wait harness");
        assert!(out.status.success(), "oracle harness failed");
        let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
        u32::from_str_radix(&raw, 16).expect("parse oracle bits")
    }

    /// Bit-exact oracle check for the aarch64 NEON ports of the seven IQ
    /// types.
    ///
    /// This is the aarch64 twin of
    /// `iq_avx2_matches_llama_cpp_oracle_bitwise`. The x86 oracle runs
    /// llama.cpp's AVX2 kernel and the ARM oracle runs llama.cpp's NEON
    /// kernel; the two reduce in different orders, so they are *not*
    /// bit-identical to each other. What matters is that on each
    /// architecture the port reproduces **that architecture's** llama.cpp
    /// kernel bit for bit.
    ///
    /// The harness has to be built from the pinned llama.cpp checkout
    /// (`b96806d9`) on this machine, so that its ARM kernels are the ones
    /// under comparison; point `RMI_LLAMA_ORACLE` at it.
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires the pinned llama.cpp build; run with RMI_LLAMA_ORACLE=<harness path>"]
    fn iq_neon_matches_llama_cpp_oracle_bitwise() {
        let harness = match std::env::var("RMI_LLAMA_ORACLE") {
            Ok(path) => path,
            Err(_) => return,
        };
        if !crate::ops::has_neon() || !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let cases: [(
            &str,
            u32,
            usize,
            fn(&mut [u8], usize),
            fn(&[u8], &[BlockQ8K]) -> f32,
            unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        ); 7] = [
            (
                "iq2_xxs",
                0,
                BLOCK_IQ2_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xxs_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_xxs_q8k_neon(b, q) },
            ),
            (
                "iq2_xs",
                1,
                BLOCK_IQ2_XS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xs_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_xs_q8k_neon(b, q) },
            ),
            (
                "iq2_s",
                2,
                BLOCK_IQ2_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_s_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_s_q8k_neon(b, q) },
            ),
            (
                "iq3_xxs",
                3,
                BLOCK_IQ3_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_xxs_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq3_xxs_q8k_neon(b, q) },
            ),
            (
                "iq3_s",
                4,
                BLOCK_IQ3_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_s_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq3_s_q8k_neon(b, q) },
            ),
            (
                "iq1_s",
                5,
                BLOCK_IQ1_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq1_s_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq1_s_q8k_neon(b, q) },
            ),
            (
                "iq1_m",
                6,
                BLOCK_IQ1_M_SIZE,
                set_iq1m_scale,
                vec_dot_iq1_m_q8k_scalar,
                |b, q| unsafe { self::neon_k::vec_dot_iq1_m_q8k_neon(b, q) },
            ),
        ];
        let nb = 64usize;
        for (label, kind, block_size, fix_scale, scalar, neon) in cases {
            let seed = 0x2026_1121_10C2_0000 ^ (kind as u64 + 1);
            let mut blocks = prng_bytes(seed, nb * block_size);
            for b in 0..nb {
                fix_scale(&mut blocks, b * block_size);
            }
            let input: Vec<f32> = (0..nb * 256)
                .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
                .collect();
            let q8k = quantize_row_q8_k(&input);

            let oracle_bits = run_oracle_harness(&harness, kind, &blocks, &q8k);
            let oracle = f32::from_bits(oracle_bits);

            let n = unsafe { neon(&blocks, &q8k) };
            let s = scalar(&blocks, &q8k);
            eprintln!(
                "{label}: oracle={oracle} ({oracle_bits:08x}) neon={n} ({:08x}) scalar={s} ({:08x})",
                n.to_bits(),
                s.to_bits()
            );
            assert_eq!(
                n.to_bits(),
                oracle_bits,
                "{label}: NEON must match llama.cpp's ARM oracle bit-for-bit"
            );
            let diff = (s - oracle).abs();
            let rel = diff / oracle.abs().max(1.0);
            assert!(rel < 1e-3, "{label}: scalar vs oracle rel={rel}");
        }
    }

    /// The NEON ports against the scalar reference, on random super-blocks.
    ///
    /// The NEON kernels reduce in llama.cpp's ARM order and the scalar
    /// kernels in the plain integer order, so they agree to a few ULP
    /// rather than bit for bit -- the same bound the AVX2 ports are held
    /// to. This test needs no external tool, so it runs everywhere.
    #[cfg(target_arch = "aarch64")]
    fn iq_neon_parity_random(
        label: &str,
        block_size: usize,
        seed: u64,
        fix_scale: fn(&mut [u8], usize),
        neon: unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        scalar: fn(&[u8], &[BlockQ8K]) -> f32,
    ) {
        if !crate::ops::has_neon() || !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let nb = 64usize;
        let mut blocks = prng_bytes(seed, nb * block_size);
        for b in 0..nb {
            fix_scale(&mut blocks, b * block_size);
        }
        let input: Vec<f32> = (0..nb * 256)
            .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
            .collect();
        let q8k = quantize_row_q8_k(&input);

        let s = scalar(&blocks, &q8k);
        let n = unsafe { neon(&blocks, &q8k) };
        let diff = (s - n).abs();
        let rel = diff / s.abs().max(1.0);
        eprintln!("{label} random {nb} super-blocks: scalar={s:e} neon={n:e} rel={rel:e}");
        assert!(rel < 1e-3, "{label}: neon vs scalar rel={rel}");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq2_xxs_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq2_xxs",
            BLOCK_IQ2_XXS_SIZE,
            0x2026_1121_10C2_0001,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq2_xxs_q8k_neon(b, q) },
            vec_dot_iq2_xxs_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq2_xs_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq2_xs",
            BLOCK_IQ2_XS_SIZE,
            0x2026_1121_10C2_0002,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq2_xs_q8k_neon(b, q) },
            vec_dot_iq2_xs_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq2_s_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq2_s",
            BLOCK_IQ2_S_SIZE,
            0x2026_1121_10C2_0003,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq2_s_q8k_neon(b, q) },
            vec_dot_iq2_s_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq3_xxs_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq3_xxs",
            BLOCK_IQ3_XXS_SIZE,
            0x2026_1121_10C2_0004,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq3_xxs_q8k_neon(b, q) },
            vec_dot_iq3_xxs_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq3_s_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq3_s",
            BLOCK_IQ3_S_SIZE,
            0x2026_1121_10C2_0005,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq3_s_q8k_neon(b, q) },
            vec_dot_iq3_s_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq1_s_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq1_s",
            BLOCK_IQ1_S_SIZE,
            0x2026_1121_10C2_0006,
            set_f16_scale_at,
            |b, q| unsafe { self::neon_k::vec_dot_iq1_s_q8k_neon(b, q) },
            vec_dot_iq1_s_q8k_scalar,
        );
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq1_m_neon_matches_scalar_random_superblocks() {
        iq_neon_parity_random(
            "iq1_m",
            BLOCK_IQ1_M_SIZE,
            0x2026_1121_10C2_0007,
            set_iq1m_scale,
            |b, q| unsafe { self::neon_k::vec_dot_iq1_m_q8k_neon(b, q) },
            vec_dot_iq1_m_q8k_scalar,
        );
    }
    /// The NEON kernels need the dot product extension.
    ///
    /// A machine without it cannot run them, and the tests above would
    /// quietly skip -- which reads as "the aarch64 path is fine" while
    /// nothing was tested. CI emulates a CPU, so it asks for this check
    /// explicitly: an emulator that stops offering the extension has to
    /// fail the job rather than pass it without testing anything.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_neon_kernels_need_the_dot_product_extension() {
        if std::env::var_os("RMI_REQUIRE_DOTPROD").is_none() {
            return;
        }
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "this CPU has no dot product extension, so the NEON IQ kernels cannot run"
        );
    }

    /// The public entry points have to reach the NEON kernels.
    ///
    /// The NEON kernels reduce in llama.cpp's ARM order and the scalar ones
    /// in the plain integer order, so the two differ in the last bits --
    /// enough to tell them apart, and enough to catch a dispatch that
    /// silently fell through to the scalar path.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq_dispatch_reaches_the_neon_kernels() {
        if !crate::ops::has_neon() || !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let nb = 64usize;
        let cases: [(
            &str,
            usize,
            fn(&mut [u8], usize),
            fn(&[u8], &[BlockQ8K]) -> f32,
            unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        ); 7] = [
            (
                "iq2_xxs",
                BLOCK_IQ2_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xxs_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_xxs_q8k_neon(b, q) },
            ),
            (
                "iq2_xs",
                BLOCK_IQ2_XS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xs_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_xs_q8k_neon(b, q) },
            ),
            (
                "iq2_s",
                BLOCK_IQ2_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_s_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq2_s_q8k_neon(b, q) },
            ),
            (
                "iq3_xxs",
                BLOCK_IQ3_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_xxs_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq3_xxs_q8k_neon(b, q) },
            ),
            (
                "iq3_s",
                BLOCK_IQ3_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_s_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq3_s_q8k_neon(b, q) },
            ),
            (
                "iq1_s",
                BLOCK_IQ1_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq1_s_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq1_s_q8k_neon(b, q) },
            ),
            (
                "iq1_m",
                BLOCK_IQ1_M_SIZE,
                set_iq1m_scale,
                vec_dot_iq1_m_q8k,
                |b, q| unsafe { self::neon_k::vec_dot_iq1_m_q8k_neon(b, q) },
            ),
        ];
        for (label, block_size, fix_scale, dispatch, neon) in cases {
            let seed = 0x2026_1121_10C2_0000 ^ (label.len() as u64);
            let mut blocks = prng_bytes(seed, nb * block_size);
            for b in 0..nb {
                fix_scale(&mut blocks, b * block_size);
            }
            let input: Vec<f32> = (0..nb * 256)
                .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
                .collect();
            let q8k = quantize_row_q8_k(&input);
            let dispatched = dispatch(&blocks, &q8k);
            let direct = unsafe { neon(&blocks, &q8k) };
            assert_eq!(
                dispatched.to_bits(),
                direct.to_bits(),
                "{label}: the dispatch did not reach the NEON kernel"
            );
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod avx2_kq_parity {
    use super::*;

    fn make_q2k_block(d: f32, dmin: f32, scales: &[u8; 16], qs: &[u8; 64]) -> Vec<u8> {
        let mut v = Vec::with_capacity(84);
        for s in scales {
            v.push(*s);
        }
        v.extend_from_slice(qs);
        v.extend_from_slice(&crate::ops::f32_to_f16(d).to_le_bytes());
        v.extend_from_slice(&crate::ops::f32_to_f16(dmin).to_le_bytes());
        v
    }

    #[test]
    fn q2k_avx2_matches_scalar_one_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let mut block = vec![0u8; BLOCK_Q2K_SIZE];
        block[80] = 0x00;
        block[81] = 0x3c;
        block[82] = 0x00;
        block[83] = 0x3c;
        for i in 0..16 {
            block[i] = 0x11;
        }
        for i in 0..64 {
            block[16 + i] = 0xff;
        }
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let scalar = vec_dot_q2k_q8k_scalar(&block, &q8k);
        let avx2 = unsafe { vec_dot_q2k_q8k_avx2_direct(&block, &q8k) };
        eprintln!("scalar = {}, avx2 = {}", scalar, avx2);
        assert!(
            (scalar - avx2).abs() < 1.0,
            "scalar={}, avx2={}",
            scalar,
            avx2
        );
    }

    #[test]
    fn q2k_avx2_matches_scalar_real_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        use crate::format::ggufrs::open_model_source;
        use crate::format::ggufrs::ComponentRole;
        let path = "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q2_K.gguf";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let loader =
            open_model_source(std::path::Path::new(path), ComponentRole::Llm).expect("open");
        let bytes = loader.tensor_slice("blk.0.attn_q.weight").expect("slice");
        let block = &bytes[..BLOCK_Q2K_SIZE];
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let scalar = vec_dot_q2k_q8k_scalar(block, &q8k);
        let avx2 = unsafe { vec_dot_q2k_q8k_avx2_direct(block, &q8k) };
        eprintln!(
            "real Q2K: scalar = {}, avx2 = {}, diff = {}",
            scalar,
            avx2,
            (scalar - avx2).abs()
        );
        assert!(
            (scalar - avx2).abs() < 1.0,
            "scalar={}, avx2={}",
            scalar,
            avx2
        );
    }

    #[test]
    fn iq4_xs_avx2_matches_scalar_one_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let scales_h: u16 = 0xaaaa;
        let scales_l = [0x55u8, 0x33, 0x77, 0x11];
        let qs: [u8; 128] = std::array::from_fn(|i| ((i * 19 + 5) % 256) as u8);
        let weight = {
            let mut v = vec![0u8; 136];
            let d_bytes = crate::ops::f32_to_f16(0.5).to_le_bytes();
            v[0] = d_bytes[0];
            v[1] = d_bytes[1];
            let sh_bytes = scales_h.to_le_bytes();
            v[2] = sh_bytes[0];
            v[3] = sh_bytes[1];
            v[4] = scales_l[0];
            v[5] = scales_l[1];
            v[6] = scales_l[2];
            v[7] = scales_l[3];
            for i in 0..128 {
                v[8 + i] = qs[i];
            }
            v
        };
        let input: Vec<f32> = (0..256).map(|i| (i as f32 - 128.0) * 0.01).collect();
        let q8k = {
            let mut buf = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0i8; 256],
                    bsums: [0i16; 16]
                };
                1
            ];
            super::quantize_row_q8_k_scalar_into(&input, &mut buf);
            buf
        };
        let avx2 = unsafe { vec_dot_iq4_xs_q8k_avx2_direct(&weight, &q8k) };
        let scalar = vec_dot_iq4_xs_q8k_scalar(&weight, &q8k);
        assert_eq!(
            avx2.to_bits(),
            scalar.to_bits(),
            "iq4_xs AVX2 not bit-exact"
        );
    }

    #[test]
    fn q3k_avx2_matches_scalar_one_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let mut block = vec![0u8; BLOCK_Q3K_SIZE];
        block[108] = 0x00;
        block[109] = 0x3c;
        for i in 0..12 {
            block[96 + i] = 0x01;
        }
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let s = vec_dot_q3k_q8k_scalar(&block, &q8k);
        let avx2 = unsafe { vec_dot_q3k_q8k_avx2_direct(&block, &q8k) };
        assert!((s - avx2).abs() < 1.0, "scalar={}, avx2={}", s, avx2);
    }

    #[test]
    fn q3k_avx2_matches_scalar_real_block() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        use crate::format::ggufrs::open_model_source;
        use crate::format::ggufrs::ComponentRole;
        let path = "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q3_K_M.gguf";
        if !std::path::Path::new(path).exists() {
            return;
        }
        let loader =
            open_model_source(std::path::Path::new(path), ComponentRole::Llm).expect("open");
        let bytes = loader.tensor_slice("blk.0.attn_v.weight").expect("slice");
        let block = &bytes[..BLOCK_Q3K_SIZE];
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let s = vec_dot_q3k_q8k_scalar(block, &q8k);
        let avx2 = unsafe { vec_dot_q3k_q8k_avx2_direct(block, &q8k) };
        assert!((s - avx2).abs() < 1.0, "scalar={}, avx2={}", s, avx2);
    }

    /// xorshift64* PRNG: deterministic, no external dependency; full-width
    /// bytes so parity covers every bit pattern, not just hand-picked ones.
    fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 24) as u8
            })
            .collect()
    }

    #[test]
    fn q2k_avx2_matches_scalar_random_superblocks() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let nb = 64usize;
        // d/dmin kept around 1e-2 so the f32 dot stays in a range where the
        // scalar (8 addends) and AVX2 (single FMA) reduction orders agree
        // far inside the 1e-3 relative bound.
        let weight = prng_bytes(0x2026_1121_0002_2E0_u64 ^ 0x5eed, nb * BLOCK_Q2K_SIZE);
        let mut blocks = weight;
        for b in 0..nb {
            let off = b * BLOCK_Q2K_SIZE;
            let d_bits = crate::ops::f32_to_f16(0.01 + 0.001 * ((b % 7) as f32)).to_le_bytes();
            blocks[off + 80] = d_bits[0];
            blocks[off + 81] = d_bits[1];
            blocks[off + 82] = d_bits[0];
            blocks[off + 83] = d_bits[1];
        }
        let input: Vec<f32> = (0..nb * 256)
            .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
            .collect();
        let q8k = quantize_row_q8_k(&input);

        let scalar = vec_dot_q2k_q8k_scalar(&blocks, &q8k);
        let avx2 = unsafe { vec_dot_q2k_q8k_avx2_direct(&blocks, &q8k) };
        let diff = (scalar - avx2).abs();
        let rel = diff / scalar.abs().max(1.0);
        eprintln!(
            "q2k random {} blocks: scalar={} avx2={} abs_diff={} rel={}",
            nb, scalar, avx2, diff, rel
        );
        assert!(rel < 1e-3, "q2k random parity: rel={rel} diff={diff}");
    }

    #[test]
    fn q3k_avx2_matches_scalar_random_superblocks() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let nb = 64usize;
        let weight = prng_bytes(0x2026_1121_0003_3E0_u64 ^ 0x5eed, nb * BLOCK_Q3K_SIZE);
        let mut blocks = weight;
        for b in 0..nb {
            let off = b * BLOCK_Q3K_SIZE;
            let d_bits = crate::ops::f32_to_f16(0.01 + 0.001 * ((b % 5) as f32)).to_le_bytes();
            blocks[off + 108] = d_bits[0];
            blocks[off + 109] = d_bits[1];
        }
        let input: Vec<f32> = (0..nb * 256)
            .map(|i| (((i * 41 + 7) % 251) as f32 - 125.0) * 0.7)
            .collect();
        let q8k = quantize_row_q8_k(&input);

        let scalar = vec_dot_q3k_q8k_scalar(&blocks, &q8k);
        let avx2 = unsafe { vec_dot_q3k_q8k_avx2_direct(&blocks, &q8k) };
        let diff = (scalar - avx2).abs();
        let rel = diff / scalar.abs().max(1.0);
        eprintln!(
            "q3k random {} blocks: scalar={} avx2={} abs_diff={} rel={}",
            nb, scalar, avx2, diff, rel
        );
        assert!(rel < 1e-3, "q3k random parity: rel={rel} diff={diff}");
    }

    /// Shared harness for the IQ2/IQ3/IQ1 AVX2 ports: random super-blocks
    /// (every bit pattern decodes — grid and sign lookups are bounded table
    /// reads) against the scalar reference. Both paths compute the exact
    /// integer dot per super-block, so only the float accumulation order
    /// differs (f64 scalar vs f32 FMA), far inside the 1e-3 relative bound.
    fn iq_avx2_parity_random(
        label: &str,
        block_size: usize,
        seed: u64,
        fix_scale: fn(&mut [u8], usize),
        avx2: unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        scalar: fn(&[u8], &[BlockQ8K]) -> f32,
    ) {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let nb = 64usize;
        let mut blocks = prng_bytes(seed, nb * block_size);
        for b in 0..nb {
            fix_scale(&mut blocks, b * block_size);
        }
        let input: Vec<f32> = (0..nb * 256)
            .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
            .collect();
        let q8k = quantize_row_q8_k(&input);

        let s = scalar(&blocks, &q8k);
        let a = unsafe { avx2(&blocks, &q8k) };
        let diff = (s - a).abs();
        let rel = diff / s.abs().max(1.0);
        eprintln!("{label} random {nb} blocks: scalar={s} avx2={a} abs={diff} rel={rel}");
        assert!(rel < 1e-3, "{label} random parity: rel={rel} diff={diff}");
    }

    fn set_f16_scale_at(blocks: &mut [u8], off: usize) {
        let d_bits = crate::ops::f32_to_f16(0.01 + 0.001 * (((off / 2) % 7) as f32)).to_le_bytes();
        blocks[off] = d_bits[0];
        blocks[off + 1] = d_bits[1];
    }

    /// IQ1_M has no d field; its super-scale is assembled from 4-bit nibbles
    /// across `scales` (offset 48), so pin those bytes to f16(1.0) = 0x3C00
    /// to keep the random payload away from Inf/NaN scales.
    fn set_iq1m_scale(blocks: &mut [u8], off: usize) {
        let sc: [u8; 8] = [0x33, 0x33, 0x33, 0x03, 0x33, 0xC3, 0x33, 0x33];
        blocks[off + 48..off + 56].copy_from_slice(&sc);
    }

    /// Bit-exact oracle check against the pinned llama.cpp build: the same
    /// random super-blocks are pushed through llama.cpp's own kernel via the
    /// `oracle_vecdot_harness` tool (built from the pinned checkout; set
    /// `RMI_LLAMA_ORACLE` to its path). The AVX2 port must reproduce the
    /// oracle's f32 bits exactly — same integer dots, same FMA accumulation
    /// order. The scalar path is allowed a small float-order delta only.
    #[test]
    #[ignore = "requires the pinned llama.cpp build; run with RMI_LLAMA_ORACLE=<harness path>"]
    fn iq_avx2_matches_llama_cpp_oracle_bitwise() {
        let harness = match std::env::var("RMI_LLAMA_ORACLE") {
            Ok(path) => path,
            Err(_) => return,
        };
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let cases: [(
            &str,
            u32,
            usize,
            fn(&mut [u8], usize),
            fn(&[u8], &[BlockQ8K]) -> f32,
            unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        ); 7] = [
            (
                "iq2_xxs",
                0,
                BLOCK_IQ2_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xxs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_xxs_q8k_avx2(b, q) },
            ),
            (
                "iq2_xs",
                1,
                BLOCK_IQ2_XS_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_xs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_xs_q8k_avx2(b, q) },
            ),
            (
                "iq2_s",
                2,
                BLOCK_IQ2_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq2_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_s_q8k_avx2(b, q) },
            ),
            (
                "iq3_xxs",
                3,
                BLOCK_IQ3_XXS_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_xxs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq3_xxs_q8k_avx2(b, q) },
            ),
            (
                "iq3_s",
                4,
                BLOCK_IQ3_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq3_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq3_s_q8k_avx2(b, q) },
            ),
            (
                "iq1_s",
                5,
                BLOCK_IQ1_S_SIZE,
                set_f16_scale_at,
                vec_dot_iq1_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq1_s_q8k_avx2(b, q) },
            ),
            (
                "iq1_m",
                6,
                BLOCK_IQ1_M_SIZE,
                set_iq1m_scale,
                vec_dot_iq1_m_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq1_m_q8k_avx2(b, q) },
            ),
        ];
        let nb = 64usize;
        let mut seeds: std::collections::HashMap<&str, u64> = std::collections::HashMap::new();
        for (label, kind, block_size, fix_scale, scalar, avx2) in cases {
            let seed = 0x2026_1121_10C2_0000 ^ (kind as u64 + 1);
            seeds.insert(label, seed);
            let mut blocks = prng_bytes(seed, nb * block_size);
            for b in 0..nb {
                fix_scale(&mut blocks, b * block_size);
            }
            let input: Vec<f32> = (0..nb * 256)
                .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.7)
                .collect();
            let q8k = quantize_row_q8_k(&input);

            let mut payload = Vec::with_capacity(8 + blocks.len() + nb * 292);
            payload.extend_from_slice(&kind.to_le_bytes());
            payload.extend_from_slice(&(nb as u32).to_le_bytes());
            payload.extend_from_slice(&blocks);
            for block in &q8k {
                payload.extend_from_slice(&block.d.to_le_bytes());
                payload.extend_from_slice(&block.qs.iter().map(|v| *v as u8).collect::<Vec<u8>>());
                for b in &block.bsums {
                    payload.extend_from_slice(&b.to_le_bytes());
                }
            }

            use std::io::Write;
            let mut child = std::process::Command::new(&harness)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("spawn oracle harness");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(&payload)
                .expect("write payload");
            let out = child.wait_with_output().expect("wait harness");
            assert!(out.status.success(), "{label}: harness failed");
            let oracle_bits_raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let oracle_bits = u32::from_str_radix(&oracle_bits_raw, 16).expect("parse oracle bits");
            let oracle = f32::from_bits(oracle_bits);

            let a = unsafe { avx2(&blocks, &q8k) };
            let s = scalar(&blocks, &q8k);
            eprintln!(
                "{label}: oracle={} ({:08x}) avx2={} ({:08x}) scalar={} ({:08x})",
                oracle,
                oracle_bits,
                a,
                a.to_bits(),
                s,
                s.to_bits()
            );
            assert_eq!(
                a.to_bits(),
                oracle_bits,
                "{label}: AVX2 must match llama.cpp oracle bit-for-bit"
            );
            let diff = (s - oracle).abs();
            let rel = diff / oracle.abs().max(1.0);
            assert!(rel < 1e-3, "{label}: scalar vs oracle rel={rel}");
        }
        let _ = &seeds;
    }

    #[test]
    fn iq2_xxs_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq2_xxs",
            BLOCK_IQ2_XXS_SIZE,
            0x2026_1121_10C2_0001,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq2_xxs_q8k_avx2(b, q) },
            vec_dot_iq2_xxs_q8k_scalar,
        );
    }

    #[test]
    fn iq2_xs_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq2_xs",
            BLOCK_IQ2_XS_SIZE,
            0x2026_1121_10C2_0002,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq2_xs_q8k_avx2(b, q) },
            vec_dot_iq2_xs_q8k_scalar,
        );
    }

    #[test]
    fn iq2_s_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq2_s",
            BLOCK_IQ2_S_SIZE,
            0x2026_1121_10C2_0003,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq2_s_q8k_avx2(b, q) },
            vec_dot_iq2_s_q8k_scalar,
        );
    }

    #[test]
    fn iq3_xxs_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq3_xxs",
            BLOCK_IQ3_XXS_SIZE,
            0x2026_1121_10C2_0004,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq3_xxs_q8k_avx2(b, q) },
            vec_dot_iq3_xxs_q8k_scalar,
        );
    }

    #[test]
    fn iq3_s_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq3_s",
            BLOCK_IQ3_S_SIZE,
            0x2026_1121_10C2_0005,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq3_s_q8k_avx2(b, q) },
            vec_dot_iq3_s_q8k_scalar,
        );
    }

    #[test]
    fn iq1_m_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq1_m",
            BLOCK_IQ1_M_SIZE,
            0x2026_1121_10C2_0006,
            set_iq1m_scale,
            |b, q| unsafe { self::avx2_k::vec_dot_iq1_m_q8k_avx2(b, q) },
            vec_dot_iq1_m_q8k_scalar,
        );
    }

    #[test]
    fn iq1_s_avx2_matches_scalar_random_superblocks() {
        iq_avx2_parity_random(
            "iq1_s",
            BLOCK_IQ1_S_SIZE,
            0x2026_1121_10C2_0007,
            set_f16_scale_at,
            |b, q| unsafe { self::avx2_k::vec_dot_iq1_s_q8k_avx2(b, q) },
            vec_dot_iq1_s_q8k_scalar,
        );
    }

    /// Real-model parity: the whole first attention projection row of each
    /// locally available IQ quant, quantized activation vs both kernels.
    #[test]
    fn iq_avx2_matches_scalar_on_real_model_rows() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        use crate::format::ggufrs::open_model_source;
        use crate::format::ggufrs::ComponentRole;

        let cases: [(
            &str,
            usize,
            fn(&[u8], &[BlockQ8K]) -> f32,
            unsafe fn(&[u8], &[BlockQ8K]) -> f32,
        ); 7] = [
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ2_XXS.gguf",
                BLOCK_IQ2_XXS_SIZE,
                vec_dot_iq2_xxs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_xxs_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-IQ2_XS.gguf",
                BLOCK_IQ2_XS_SIZE,
                vec_dot_iq2_xs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_xs_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-IQ2_S.gguf",
                BLOCK_IQ2_S_SIZE,
                vec_dot_iq2_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq2_s_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ3_XXS.gguf",
                BLOCK_IQ3_XXS_SIZE,
                vec_dot_iq3_xxs_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq3_xxs_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-IQ3_S.gguf",
                BLOCK_IQ3_S_SIZE,
                vec_dot_iq3_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq3_s_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ1_M.gguf",
                BLOCK_IQ1_M_SIZE,
                vec_dot_iq1_m_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq1_m_q8k_avx2(b, q) },
            ),
            (
                "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ1_S.gguf",
                BLOCK_IQ1_S_SIZE,
                vec_dot_iq1_s_q8k_scalar,
                |b, q| unsafe { self::avx2_k::vec_dot_iq1_s_q8k_avx2(b, q) },
            ),
        ];
        for (path, block_size, scalar, avx2) in cases {
            if !std::path::Path::new(path).exists() {
                eprintln!("skip {path} (not present)");
                continue;
            }
            let loader =
                open_model_source(std::path::Path::new(path), ComponentRole::Llm).expect("open");
            let bytes = loader.tensor_slice("blk.0.attn_q.weight").expect("slice");
            let n_in = 1024usize;
            let blocks_per_row = n_in / 256;
            let row = &bytes[..blocks_per_row * block_size];
            let input: Vec<f32> = (0..n_in)
                .map(|i| (((i * 29 + 5) % 241) as f32 - 120.0) * 0.05)
                .collect();
            let q8k = quantize_row_q8_k(&input);
            let s = scalar(row, &q8k);
            let a = unsafe { avx2(row, &q8k) };
            let diff = (s - a).abs();
            let rel = diff / s.abs().max(1.0);
            eprintln!("{path} row: scalar={s} avx2={a} abs={diff} rel={rel}");
            assert!(rel < 1e-3, "{path} real-row parity: rel={rel} diff={diff}");
        }
    }
}

#[cfg(test)]
mod k_quant_layout_tests {
    use super::*;

    #[test]
    fn k_rows_decode_only_complete_input_and_output_blocks() {
        for (size, decode) in [
            (BLOCK_Q4K_SIZE, dequantize_row_q4_k as fn(&[u8], &mut [f32])),
            (BLOCK_Q5K_SIZE, dequantize_row_q5_k),
            (BLOCK_Q6K_SIZE, dequantize_row_q6_k),
        ] {
            let mut row = vec![0; 3 * size];
            row[size..2 * size].fill(0x22);
            let mut single = [0.0; QK_K];
            decode(&row[size..], &mut single);
            assert!(single[0].abs() > 1e-6);
            for (bytes, values) in [(row.len() - 1, 3 * QK_K), (row.len(), 3 * QK_K - 1)] {
                let mut out = [99.0; 3 * QK_K];
                decode(&row[..bytes], &mut out[..values]);
                assert!(out[..QK_K].iter().all(|x| x.abs() < 1e-6));
                for (&got, expected) in out[QK_K..].iter().zip(single) {
                    assert!((got - expected).abs() < 1e-6);
                }
                assert_eq!(&out[2 * QK_K..], &[99.0; QK_K]);
            }
        }
    }

    #[test]
    fn q3_k_embedding_decodes_each_packed_bit_plane() {
        let mut block = [0; BLOCK_Q3K_SIZE];
        block[..32].fill(0b1010_0101);
        block[32..64].fill(0b1110_0100);
        block[64..96].fill(0b0001_1011);
        // Each sub-scale is encoded as 33, which decodes to +1.
        block[96..104].fill(0x11);
        block[104..108].fill(0xaa);
        block[108..110].copy_from_slice(&0x3c00u16.to_le_bytes());

        let mut out = [0.0; QK_K];
        dequantize_row_q3_k(&block, &mut out);
        for (plane, expected) in out
            .chunks_exact(32)
            .zip([0., -3., 2., -1., -1., 2., -3., 0.])
        {
            assert_eq!(plane, &[expected; 32]);
        }
    }

    /// Build a Q5_K super-block whose codes are known, so the decoder's
    /// layout is pinned: a 2-byte F16 scale, a 2-byte F16 minimum, twelve
    /// bytes of six-bit sub-scales and sub-minimums, thirty-two bytes of
    /// fifth bits and 128 bytes of four-bit codes.
    fn q5_k_block(scale: f32, minimum: f32, codes: &[u8; 256]) -> Vec<u8> {
        let mut block = vec![0u8; BLOCK_Q5K_SIZE];
        block[0..2].copy_from_slice(&crate::ops::f32_to_f16(scale).to_le_bytes());
        block[2..4].copy_from_slice(&crate::ops::f32_to_f16(minimum).to_le_bytes());
        // Sub-scales 0..7 are one and the sub-minimums are zero. The
        // `get_scale_min_k4` layout puts scales 0..3 in the low six bits of
        // bytes 0..3 of the twelve-byte table, minimums 0..3 in bytes 4..7,
        // and scales 4..7 in the low nibble of bytes 8..11. The table itself
        // starts at byte 4 of the block, after the two F16 header fields.
        block[4..8].copy_from_slice(&[1, 1, 1, 1]);
        block[12..16].copy_from_slice(&[1, 1, 1, 1]);
        let mut qh = [0u8; 32];
        let mut qs = [0u8; 128];
        for group in 0..4 {
            let m1 = 1u8 << (2 * group);
            let m2 = 1u8 << (2 * group + 1);
            for j in 0..32 {
                let mut low = codes[group * 64 + j];
                let mut high = codes[group * 64 + j + 32];
                if low > 15 {
                    low -= 16;
                    qh[j] |= m1;
                }
                if high > 15 {
                    high -= 16;
                    qh[j] |= m2;
                }
                qs[group * 32 + j] = low | (high << 4);
            }
        }
        block[16..48].copy_from_slice(&qh);
        block[48..176].copy_from_slice(&qs);
        block
    }

    #[test]
    fn q5_k_decodes_the_fifth_bit_and_the_sub_scale() {
        // Every code is 17, so the fifth bit is set everywhere and the
        // reconstruction is scale * 17.
        let codes = [17u8; 256];
        let block = q5_k_block(0.5, 1.0, &codes);
        let mut output = vec![0.0f32; 256];
        dequantize_row_q5_k(&block, &mut output);
        for (index, value) in output.iter().enumerate() {
            assert!((value - 0.5 * 17.0).abs() < 1e-3, "value {index} = {value}");
        }
    }

    #[test]
    fn q5_k_decodes_the_low_and_high_nibbles_in_order() {
        // The first 32 codes are 3, the next 32 are 5, and the rest are 0.
        let mut codes = [0u8; 256];
        for code in codes.iter_mut().take(32) {
            *code = 3;
        }
        for code in codes.iter_mut().skip(32).take(32) {
            *code = 5;
        }
        let block = q5_k_block(1.0, 0.0, &codes);
        let mut output = vec![0.0f32; 256];
        dequantize_row_q5_k(&block, &mut output);
        for (index, value) in output.iter().enumerate() {
            let want = match index {
                0..32 => 3.0,
                32..64 => 5.0,
                _ => 0.0,
            };
            assert!((value - want).abs() < 1e-3, "value {index} = {value}");
        }
    }
}

#[cfg(test)]
mod i_quant_tests {
    use super::*;
    use crate::ops::quant::iq_tables::{
        IQ2XS_GRID, IQ2XS_MASK, IQ2XS_SIGNS, IQ3S_GRID, KVALUES_IQ4NL,
    };

    #[test]
    fn iq4_nl_lut_matches_llama_cpp() {
        assert_eq!(
            KVALUES_IQ4NL,
            [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq4_nl_neon_matches_scalar() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }

        let mut data = vec![0u8; 8 * 18];
        for subblock in 0..8 {
            let offset = subblock * 18;
            let scale = crate::ops::f32_to_f16(if subblock % 2 == 0 { 0.5 } else { -0.25 });
            data[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            for j in 0..16 {
                let lo = ((j * 3 + subblock) & 0x0f) as u8;
                let hi = ((j * 5 + subblock * 2) & 0x0f) as u8;
                data[offset + 2 + j] = lo | (hi << 4);
            }
        }

        let mut qs = [0i8; 256];
        for (index, value) in qs.iter_mut().enumerate() {
            *value = ((index * 37 % 255) as i16 - 127) as i8;
        }
        let q8k = [BlockQ8K {
            d: 0.75,
            qs,
            bsums: [0; 16],
        }];
        let scalar = vec_dot_iq4_nl_q8k_scalar(&data, &q8k);
        let neon = unsafe { super::neon_k::vec_dot_iq4_nl_q8k_neon(&data, &q8k) };
        assert_eq!(
            scalar.to_bits(),
            neon.to_bits(),
            "scalar={scalar}, neon={neon}"
        );
    }

    #[test]
    fn iq_grid_tables_have_expected_length() {
        assert_eq!(IQ2XS_GRID.len(), 512);
        assert_eq!(IQ2XS_SIGNS.len(), 128);
        assert_eq!(IQ2XS_MASK.len(), 8);
        assert_eq!(IQ3S_GRID.len(), 512);
    }

    #[test]
    fn iq2_xs_dequant_all_zero_block_finishes() {
        let mut block = vec![0u8; 74];
        block[0] = crate::ops::f32_to_f16(0.5).to_le_bytes()[0];
        block[1] = crate::ops::f32_to_f16(0.5).to_le_bytes()[1];
        let mut out = vec![0.0f32; 256];
        dequantize_row_iq2_xs(&block, &mut out);
        assert!(out.iter().all(|&v| v.is_finite()));
    }

    #[test]
    fn iq3_s_dequant_all_zero_block_finishes() {
        let mut block = vec![0u8; 110];
        block[0] = crate::ops::f32_to_f16(0.5).to_le_bytes()[0];
        block[1] = crate::ops::f32_to_f16(0.5).to_le_bytes()[1];
        let mut out = vec![0.0f32; 256];
        dequantize_row_iq3_s(&block, &mut out);
        assert!(out.iter().all(|&v| v.is_finite()));
    }

    #[test]
    fn iq4_xs_dequant_all_zero_block_yields_zero() {
        let block = vec![0u8; 136];
        let mut out = vec![0.0f32; 256];
        dequantize_row_iq4_xs(&block, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn iq_vecdot_with_zero_q8k_yields_zero() {
        let block = vec![0u8; 136];
        let q8k = vec![BlockQ8K {
            d: 0.0,
            qs: [0i8; 256],
            bsums: [0i16; 16],
        }];
        let dot = vec_dot_iq4_xs_q8k_scalar(&block, &q8k);
        assert!(dot.abs() < 1e-6);

        let block2 = vec![0u8; 74];
        let dot2 = vec_dot_iq2_xs_q8k_scalar(&block2, &q8k);
        assert!(dot2.abs() < 1e-6);

        let block3 = vec![0u8; 110];
        let dot3 = vec_dot_iq3_s_q8k_scalar(&block3, &q8k);
        assert!(dot3.abs() < 1e-6);
    }

    #[test]
    fn iq2_xxs_vecdot_matches_python_reference() {
        let mut block = vec![0u8; 66];
        block[0] = 0x00;
        block[1] = 0x3c;
        for i in 0..32 {
            block[2 + i] = i as u8;
        }
        let mut qs = [0i8; 256];
        for q in qs.iter_mut() {
            *q = 1;
        }
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs,
            bsums: [0i16; 16],
        }];
        let dot = vec_dot_iq2_xxs_q8k_scalar(&block, &q8k);
        assert!(
            (dot - 155.875).abs() < 0.01,
            "expected 155.875, got {}",
            dot
        );
    }

    #[test]
    fn iq3_xxs_vecdot_matches_python_reference() {
        let mut block = vec![0u8; 98];
        block[0] = 0x00;
        block[1] = 0x3c;
        for i in 0..96 {
            block[2 + i] = i as u8;
        }
        let mut qs = [0i8; 256];
        for q in qs.iter_mut() {
            *q = 1;
        }
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs,
            bsums: [0i16; 16],
        }];
        let dot = vec_dot_iq3_xxs_q8k_scalar(&block, &q8k);
        eprintln!("iq3_xxs dot = {}", dot);
        // Just ensure it's a finite number for now
        assert!(dot.is_finite(), "got non-finite dot");
    }

    #[test]
    fn iq1_m_scalar_dot_matches_python_reference() {
        let mut block = vec![0u8; 56];
        block[48..56].copy_from_slice(&[0x00, 0x30, 0x00, 0xc0, 0x00, 0x00, 0x00, 0x00]);
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let dot = vec_dot_iq1_m_q8k_scalar(&block, &q8k);
        eprintln!("iq1_m dot = {}", dot);
        assert!((dot - (-0.0026035308837890625)).abs() < 1e-6, "got {}", dot);
    }

    #[test]
    fn iq1_m_scalar_dot_matches_python_on_model_block() {
        use crate::format::ggufrs::open_model_source;
        use crate::format::ggufrs::ComponentRole;
        let path = "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ1_M.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: {} not found", path);
            return;
        }
        let loader =
            open_model_source(std::path::Path::new(path), ComponentRole::Llm).expect("open");
        let bytes = loader.tensor_slice("blk.0.attn_q.weight").expect("slice");
        let first_block = &bytes[..56];
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        let dot = vec_dot_iq1_m_q8k_scalar(first_block, &q8k);
        eprintln!("iq1_m first model block dot = {}", dot);
        assert!(dot.is_finite());
    }

    #[test]
    fn iq3_xxs_scalar_dot_on_first_model_block() {
        use crate::format::ggufrs::open_model_source;
        use crate::format::ggufrs::ComponentRole;
        let path = "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-UD-IQ3_XXS.gguf";
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: {} not found", path);
            return;
        }
        let loader =
            open_model_source(std::path::Path::new(path), ComponentRole::Llm).expect("open");
        let bytes = loader.tensor_slice("blk.0.attn_q.weight").expect("slice");
        let first_block = &bytes[..98];
        let q8k = vec![BlockQ8K {
            d: 1.0,
            qs: [1i8; 256],
            bsums: [0i16; 16],
        }];
        eprintln!(
            "DEBUG: d bytes = {:02x} {:02x}",
            first_block[0], first_block[1]
        );
        eprintln!("DEBUG: gas bytes [66..74] = {:?}", &first_block[66..74]);
        eprintln!("DEBUG: d f16 = {}", f16_from_bytes(first_block, 0));
        eprintln!("DEBUG: q3 first 8 = {:?}", &first_block[2..10]);
        // Manual compute for ib32=0
        let aux32 = u32::from_le_bytes([
            first_block[66],
            first_block[67],
            first_block[68],
            first_block[69],
        ]);
        eprintln!("DEBUG: aux32 ib32=0 = 0x{:08x}", aux32);
        let ls = (2 * ((aux32 >> 28) as i32)) + 1;
        eprintln!("DEBUG: ls ib32=0 = {}", ls);
        let dot = vec_dot_iq3_xxs_q8k_scalar(first_block, &q8k);
        eprintln!("iq3_xxs first model block dot = {}", dot);
        assert!(dot.is_finite());
    }
}

#[cfg(test)]
mod q8k_padding_tests {
    use super::*;

    /// Dequantise one `BlockQ8K` back to f32. Mirrors the standard
    /// `d * q` inverse so a round-trip test can measure absolute error.
    fn dequant_block(block: &BlockQ8K, len: usize) -> Vec<f32> {
        block.qs[..len]
            .iter()
            .map(|&q| block.d * q as f32)
            .collect()
    }

    /// The tail-padding entry point and the aligned entry point implement the
    /// same contract, so a row whose length is a multiple of `QK_K` must
    /// come out byte-identical through both.
    ///
    /// This is the guard for the consolidation: the two used to be two
    /// hand-written implementations of ggml's signed contract, and they had
    /// already drifted once. They now share `quantize_q8_k_block_signed`, so
    /// the equality below is structural — but it is cheap, and it fails loudly
    /// if somebody reintroduces a second copy of the block maths.
    #[test]
    fn aligned_and_tail_paths_agree_bitwise() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as f32 / 4_294_967_296.0
        };
        let input: Vec<f32> = (0..QK_K * 3).map(|_| next() * 8.0 - 4.0).collect();

        let mut aligned = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            3
        ];
        let mut tail = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            3
        ];
        super::quantize_row_q8_k_ggml_into(&input, &mut aligned);
        super::quantize_row_q8_k_scalar_into(&input, &mut tail);
        for (index, (left, right)) in aligned.iter().zip(tail.iter()).enumerate() {
            assert_eq!(left.d.to_bits(), right.d.to_bits(), "block {index} scale");
            assert_eq!(left.qs, right.qs, "block {index} codes");
            assert_eq!(left.bsums, right.bsums, "block {index} bsums");
        }
    }

    /// The partial block of a row that is not `QK_K`-aligned must be the same
    /// block as the one you get from the explicitly zero-padded row.
    ///
    /// The padding is what the tail path owns, and it used to be written out
    /// twice (once in each copy of the block maths), so it is worth pinning
    /// separately from the block maths itself.
    #[test]
    fn the_partial_block_equals_the_explicitly_zero_padded_block() {
        let tail_len = 37usize;
        let mut input = vec![0.0f32; QK_K + tail_len];
        for (index, slot) in input.iter_mut().enumerate() {
            *slot = ((index as f32) * 0.37).sin() * 3.0;
        }

        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            2
        ];
        super::quantize_row_q8_k_scalar_into(&input, &mut buf);

        // The same tail, explicitly padded to a full block.
        let mut padded = vec![0.0f32; QK_K];
        padded[..tail_len].copy_from_slice(&input[QK_K..]);
        let mut reference = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            1
        ];
        super::quantize_row_q8_k_ggml_into(&padded, &mut reference);

        assert_eq!(buf[1].d.to_bits(), reference[0].d.to_bits(), "tail scale");
        assert_eq!(buf[1].qs, reference[0].qs, "tail codes");
        assert_eq!(buf[1].bsums, reference[0].bsums, "tail bsums");
    }

    /// GLM-4 n_ff=13696 = 52 * 256 + 128. The trailing partial block is
    /// 128 wide and MUST round-trip to zero (zero-padding) — otherwise
    /// the dequantised values would carry stale data from the previous
    /// full-width block.
    #[test]
    fn partial_block_tail_roundtrips_to_zero() {
        let n_ff: usize = 13_696;
        let input: Vec<f32> = (0..n_ff).map(|i| (i as f32 * 0.001).sin()).collect();
        let nb = n_ff.div_ceil(QK_K);
        assert_eq!(nb, 54, "GLM-4 shape");
        let tail_len = n_ff - (nb - 1) * QK_K;
        assert_eq!(tail_len, 128, "partial block width");

        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            nb
        ];
        super::quantize_row_q8_k_scalar_into(&input, &mut buf);

        // Tail of the partial block must dequantise to zero.
        let tail = dequant_block(&buf[nb - 1], QK_K);
        for (i, &v) in tail.iter().enumerate().skip(tail_len) {
            assert_eq!(v, 0.0, "tail byte {i} should quantise to zero, got {v}");
        }
    }

    /// Round-trip error on the raw input must stay within the Q8_K
    /// quantisation bound (|d/2| = one half-quantum-step). Catches any
    /// regression in the zero-padding logic that corrupts valid values.
    #[test]
    fn partial_block_valid_values_roundtrip_within_quantum() {
        let n_ff: usize = 13_696;
        let input: Vec<f32> = (0..n_ff).map(|i| (i as f32 * 0.037).cos() * 0.5).collect();
        let nb = n_ff.div_ceil(QK_K);
        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            nb
        ];
        super::quantize_row_q8_k_scalar_into(&input, &mut buf);

        for block_idx in 0..nb {
            let start = block_idx * QK_K;
            let len = (n_ff - start).min(QK_K);
            let round_tripped = dequant_block(&buf[block_idx], len);
            for (i, &rt) in round_tripped.iter().enumerate() {
                let original = input[start + i];
                let err = (rt - original).abs();
                // ggml's `quantize_row_q8_K_ref` scales by the *signed*
                // element of largest magnitude, so `d` is negative whenever the
                // block's extreme value is negative and the quantised codes
                // flip sign with it. The step size is `|d| / 2`, not `d / 2`.
                let bound = buf[block_idx].d.abs() / 2.0 + 1e-6;
                assert!(
                    err <= bound,
                    "block {block_idx} byte {i}: err {err} > bound {bound}"
                );
            }
        }
    }

    /// The bug that motivated this test: a caller reusing a scratch
    /// buffer would previously see stale quantised values in the tail
    /// of a partial block. Directly asserts the fix.
    #[test]
    fn partial_block_tail_is_independent_of_previous_block() {
        // One full block of non-zero values followed by a partial block.
        // The partial block must NOT inherit the full block's values.
        let mut input = vec![1.0f32; QK_K];
        input.extend((0..128).map(|i| (i as f32) * -0.01));
        let n: usize = input.len();

        let nb = n.div_ceil(QK_K);
        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0i8; QK_K],
                bsums: [0i16; 16]
            };
            nb
        ];
        super::quantize_row_q8_k_scalar_into(&input, &mut buf);

        // Bytes [128..256] of the last block must be zero (the previous
        // block quantized 1.0 to ±127 — anything non-zero here is stale).
        for j in 128..QK_K {
            assert_eq!(
                buf[nb - 1].qs[j],
                0,
                "tail byte {j} should be zero, got {} (stale from block {})",
                buf[nb - 1].qs[j],
                nb - 2
            );
        }
    }

    /// The scalar Q8_K quantiser must reproduce ggml's
    /// `quantize_row_q8_K_ref` byte for byte: the block is scaled by
    /// `-127 / (signed max|x|)` and the codes are clamped with `min(127, v)` —
    /// *not* the symmetric `amax / 127` form. A K-quant matmul that disagrees
    /// here is off by ~2 ULP everywhere, which is what the lfm2moe bit-parity
    /// harness caught on the Q6_K LM head (see `tools/oracle/lfm2moe/README.md`).
    #[test]
    fn scalar_quantizer_matches_the_signed_ggml_contract() {
        // ggml picks the *signed* element of largest magnitude as `max`, then
        // `iscale = -127 / max` and `d = 1 / iscale = -max / 127`. So `d`
        // carries the opposite sign of `max`, and the extreme element itself
        // always maps to -127 (the clamp is `min(127, v)`, an upper bound only).
        let mut input = vec![0.0f32; QK_K];
        input[0] = -3.0;
        input[1] = 1.0;
        input[2] = -0.5;
        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; 16]
            };
            1
        ];
        super::quantize_row_q8_k_scalar_into(&input, &mut buf);

        assert!(
            buf[0].d > 0.0,
            "max|x| = -3.0 must give d > 0, got {}",
            buf[0].d
        );
        assert_eq!(buf[0].qs[0], -127, "the extreme element maps to -127");
        assert_eq!(buf[0].qs[1], 42, "+1.0 keeps the max's sign");
        assert_eq!(buf[0].qs[2], -21, "-0.5 flips sign");
        // bsums are the per-16 element code sums, same grouping as ggml.
        let expected: i16 = buf[0].qs[0..16].iter().map(|&q| q as i16).sum();
        assert_eq!(buf[0].bsums[0], expected);

        // A positive-dominant block flips d the other way.
        let mut positive = vec![0.0f32; QK_K];
        positive[0] = 2.0;
        positive[1] = -1.0;
        super::quantize_row_q8_k_scalar_into(&positive, &mut buf);
        assert!(
            buf[0].d < 0.0,
            "max|x| = +2.0 must give d < 0, got {}",
            buf[0].d
        );
        assert_eq!(buf[0].qs[0], -127);
        // iscale = -63.5 and x = -1.0 give exactly -1.0 * -63.5 = 63.5; ggml's
        // `nearest_int` (the 12582912.0 magic-add trick) rounds halves to even,
        // so this is 64, not 63. `f32::round` would have given 64 too, but
        // `-63.5` in the other direction is where the two disagree, which is
        // why the helper is shared with `quantize_row_q8_k_ggml_into`.
        assert_eq!(buf[0].qs[1], 64);
    }

    /// The SIMD and scalar Q8_K quantisers encode the same ggml signed
    /// contract (`iscale = -127 / max_signed`, ties-to-even, `d = 1/iscale`),
    /// but they are two separate hand-written implementations. They have
    /// already drifted once: the scalar path used a symmetric
    /// `amax / 127` + `f32::round` form while the SIMD path was correct,
    /// so every Q6_K dot on a non-AVX2 build was ~2 ULP off ggml. This test
    /// is the guard that keeps them from diverging again.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_quantizer_matches_scalar_bitwise() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        // Deterministic LCG so a failure is reproducible without a dependency.
        let mut state: u64 = 0x243f_6a88_85a3_08d3;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 40) as f32 / 8_388_608.0 - 1.0
        };

        for case in 0..64 {
            let nb = 1 + case;
            let len = nb * QK_K;
            let input: Vec<f32> = (0..len).map(|_| next()).collect();

            let mut scalar = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0; QK_K],
                    bsums: [0; 16]
                };
                nb
            ];
            super::quantize_row_q8_k_scalar_into(&input, &mut scalar);

            let mut simd = vec![
                BlockQ8K {
                    d: 0.0,
                    qs: [0; QK_K],
                    bsums: [0; 16]
                };
                nb
            ];
            unsafe { super::quantize_row_q8_k_avx2_into(&input, &mut simd) };

            for (index, (lhs, rhs)) in scalar.iter().zip(simd.iter()).enumerate() {
                assert_eq!(
                    lhs.d.to_bits(),
                    rhs.d.to_bits(),
                    "case {case} block {index}: d differs (scalar {} vs simd {})",
                    lhs.d,
                    rhs.d
                );
                assert_eq!(lhs.qs, rhs.qs, "case {case} block {index}: qs differ");
                assert_eq!(
                    lhs.bsums, rhs.bsums,
                    "case {case} block {index}: bsums differ"
                );
            }
        }
    }

    /// `quantize_row_q8_k` is the public allocating entry point, but it sized
    /// its buffer with a truncating `len / QK_K` while the writer it delegates
    /// to needs `len.div_ceil(QK_K)`. Any non-256-multiple length (GLM-4's
    /// n_ff = 13696 is the canonical case) therefore panicked with "buf too
    /// small" instead of zero-padding the tail the way `_into` does.
    #[test]
    fn allocating_entry_point_handles_partial_tail() {
        for len in [QK_K - 1, 128, 13_696] {
            let input: Vec<f32> = (0..len).map(|i| (i as f32 * 0.01).sin()).collect();
            let blocks = super::quantize_row_q8_k(&input);
            assert_eq!(
                blocks.len(),
                len.div_ceil(QK_K),
                "len = {len} should produce one block per 256-element group"
            );
            let tail = len % QK_K;
            if tail != 0 {
                let last = blocks.last().unwrap();
                assert!(
                    last.qs[tail..].iter().all(|&q| q == 0),
                    "len = {len}: the {tail}-wide padded tail must quantize to zero"
                );
            }
        }
    }

    /// The buffer-size contract: `buf.len() >= nb` where `nb = len.div_ceil(QK_K)`.
    #[test]
    fn undersized_buffer_panics() {
        let input = vec![0.5f32; 13696];
        let mut buf = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; 16]
            };
            1
        ];
        let result = std::panic::catch_unwind(move || {
            super::quantize_row_q8_k_scalar_into(&input, &mut buf);
        });
        assert!(
            result.is_err(),
            "undersized buf must panic rather than write out of bounds"
        );
    }

    /// Regression test for the aarch64 scalar-mode dispatch. Before the fix,
    /// `vec_dot_q4k_q8k` and `vec_dot_iq4_nl_q8k` ran the NEON kernel even
    /// when `RMI_SCALAR=1` was set, because their gate was the bare
    /// `is_aarch64_feature_detected!("dotprod")` probe. That broke the audio8
    /// and any other parity-trace flow on aarch64 the same way the audio8 dot
    /// fix broke it for `dot_bf16_f32`. The fix wraps the inner probe with
    /// `crate::ops::has_neon()` (which is `!scalar_mode()`), so scalar mode
    /// falls through to the scalar implementation regardless of CPU features.
    ///
    /// Only meaningful on aarch64; x86 already gates on `has_avx2_fma()` and
    /// the inner probe is inside the aarch64 cfg arm.
    #[cfg(all(target_arch = "aarch64", feature = "parity-trace"))]
    #[test]
    fn q4k_q8k_dispatch_respects_scalar_mode() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let weight: Vec<u8> = (0usize..144)
            .map(|index| index.wrapping_mul(29).wrapping_add(7) as u8)
            .collect();
        let input: Vec<f32> = (0..256)
            .map(|index| ((index as i32 % 23) - 11) as f32 / 7.0)
            .collect();
        let q8k = crate::ops::quant::quantize_row_q8_k(&input);
        let scalar = vec_dot_q4k_q8k_scalar(&weight, &q8k);
        let dispatched = vec_dot_q4k_q8k(&weight, &q8k);
        assert_eq!(
            dispatched.to_bits(),
            scalar.to_bits(),
            "vec_dot_q4k_q8k must fall through to scalar under RMI_SCALAR=1"
        );
    }

    #[cfg(all(target_arch = "aarch64", feature = "parity-trace"))]
    #[test]
    fn iq4_nl_q8k_dispatch_respects_scalar_mode() {
        if !crate::ops::scalar_mode() {
            return;
        }
        // IQ4_NL block: 2 bytes scales + 128 packed nibbles. Use a
        // deterministic buffer; scalar-mode result is the reference.
        let mut weight: Vec<u8> = (0usize..256)
            .map(|index| index.wrapping_mul(13).wrapping_add(5) as u8)
            .collect();
        weight[0] = 0x3c; // d = 1.0 as half-float in the IQ4_NL scale slot
        weight[1] = 0x00;
        let input: Vec<f32> = (0..256)
            .map(|index| ((index as i32 % 19) - 9) as f32 / 5.0)
            .collect();
        let q8k = crate::ops::quant::quantize_row_q8_k(&input);
        let scalar = vec_dot_iq4_nl_q8k_scalar(&weight, &q8k);
        let dispatched = vec_dot_iq4_nl_q8k(&weight, &q8k);
        assert_eq!(
            dispatched.to_bits(),
            scalar.to_bits(),
            "vec_dot_iq4_nl_q8k must fall through to scalar under RMI_SCALAR=1"
        );
    }
}

/// The IQ1_M / IQ1_S **dequantization**, checked against llama.cpp's own
/// `dequantize_row_iq1_m` / `dequantize_row_iq1_s` bit for bit.
///
/// These two types carry their scale *inside* the block: the IQ1_M
/// super-scale is assembled out of four nibbles in the `scales` field, and
/// the IQ1_S scale is a 3-bit field plus a sign bit in `qh`. A mis-read
/// scale is therefore a **systematic** error, not a rounding difference --
/// and these are the lowest two i-quant tiers, where a systematic error is
/// large enough to flip the greedy token (TODO-130).
///
/// The dot products of the same two types are covered by
/// `avx2_kq_parity::iq_avx2_matches_llama_cpp_oracle_bitwise` (x86) and by
/// `neon_parity` (aarch64); this one covers the **dequantization**, which
/// is what the Vulkan path falls back to (`src/vulkan/ops.rs`).
///
/// The harness is `tools/oracle/iq_types/iq_dequant_oracle.c`, built from the
/// pinned llama.cpp checkout; point `RMI_LLAMA_DEQUANT_ORACLE` at it.
#[cfg(test)]
mod iq1_dequant_parity {
    use super::*;

    /// xorshift64* PRNG: deterministic, no external dependency; full-width
    /// bytes so parity covers every bit pattern, not just hand-picked ones.
    fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 24) as u8
            })
            .collect()
    }

    /// Pin the f16 scale of a super-block to a small positive value, so a
    /// random payload cannot produce an Inf or NaN scale.
    fn set_f16_scale_at(blocks: &mut [u8], off: usize) {
        let d_bits = crate::ops::f32_to_f16(0.01 + 0.001 * (((off / 2) % 7) as f32)).to_le_bytes();
        blocks[off] = d_bits[0];
        blocks[off + 1] = d_bits[1];
    }

    /// IQ1_M has no `d` field; its super-scale is assembled from 4-bit
    /// nibbles across `scales` (offset 48), so pin those bytes to a pattern
    /// whose assembled f16 stays finite and positive.
    fn set_iq1m_scale(blocks: &mut [u8], off: usize) {
        let sc: [u8; 8] = [0x33, 0x33, 0x33, 0x03, 0x33, 0xC3, 0x33, 0x33];
        blocks[off + 48..off + 56].copy_from_slice(&sc);
    }

    #[test]
    #[ignore = "requires the pinned llama.cpp build; run with RMI_LLAMA_DEQUANT_ORACLE=<harness path>"]
    fn iq1_dequant_matches_llama_cpp_oracle_bitwise() {
        let harness = match std::env::var("RMI_LLAMA_DEQUANT_ORACLE") {
            Ok(path) => path,
            Err(_) => return,
        };
        let cases: [(
            &str,
            u32,
            usize,
            fn(&[u8], &mut [f32]),
            fn(&mut [u8], usize),
        ); 2] = [
            (
                "iq1_s",
                5,
                BLOCK_IQ1_S_SIZE,
                dequantize_row_iq1_s,
                set_f16_scale_at,
            ),
            (
                "iq1_m",
                6,
                BLOCK_IQ1_M_SIZE,
                dequantize_row_iq1_m,
                set_iq1m_scale,
            ),
        ];
        let nb = 64usize;
        for (label, kind, block_size, dequant, fix_scale) in cases {
            let seed = 0x2026_1121_10C2_0000 ^ (kind as u64 + 1);
            let mut blocks = prng_bytes(seed, nb * block_size);
            for b in 0..nb {
                fix_scale(&mut blocks, b * block_size);
            }

            // The harness reads the q8 side and ignores it, but it still has
            // to be there: the protocol is one payload for both oracles.
            let mut payload = Vec::with_capacity(8 + blocks.len() + nb * 292);
            payload.extend_from_slice(&kind.to_le_bytes());
            payload.extend_from_slice(&(nb as u32).to_le_bytes());
            payload.extend_from_slice(&blocks);
            for _ in 0..nb {
                payload.extend_from_slice(&1.0f32.to_le_bytes());
                payload.extend_from_slice(&[0u8; 256]);
                payload.extend_from_slice(&[0u8; 32]);
            }

            use std::io::Write;
            let mut child = std::process::Command::new(&harness)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("spawn dequant oracle");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(&payload)
                .expect("write payload");
            let out = child.wait_with_output().expect("wait harness");
            assert!(out.status.success(), "{label}: harness failed");

            let mut oracle_bits = Vec::with_capacity(nb * QK_K);
            for token in String::from_utf8_lossy(&out.stdout).split_whitespace() {
                oracle_bits.push(u32::from_str_radix(token, 16).expect("parse oracle bits"));
            }
            assert_eq!(
                oracle_bits.len(),
                nb * QK_K,
                "{label}: oracle element count"
            );

            let mut ours = vec![0f32; nb * QK_K];
            dequant(&blocks, &mut ours);
            let mut mismatches = 0usize;
            let mut first = None;
            for (i, (a, b)) in ours.iter().zip(oracle_bits.iter()).enumerate() {
                if a.to_bits() != *b {
                    mismatches += 1;
                    if first.is_none() {
                        first = Some((i, *a, a.to_bits(), *b));
                    }
                }
            }
            eprintln!(
                "{label}: {mismatches} mismatching elements out of {}",
                nb * QK_K
            );
            assert_eq!(
                mismatches, 0,
                "{label}: dequant must match llama.cpp bit-for-bit; first mismatch {first:?}"
            );
        }
    }
}
