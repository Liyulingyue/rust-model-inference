//! Q8_0 quantization kernels.

pub fn quantize_q8_0_into(input: &[f32], n: usize, q8: &mut [u8], scales: &mut [f32]) {
    let blocks = n / 32;
    #[cfg(target_arch = "x86_64")]
    {
        if super::super::has_avx2_fma() {
            unsafe {
                quantize_q8_0_into_avx2(input, n, q8, scales);
                return;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if super::super::has_neon() {
            unsafe {
                quantize_q8_0_into_neon_range(input, n, q8, scales, 0, blocks);
                return;
            }
        }
    }
    quantize_q8_0_into_scalar_range(input, n, q8, scales, 0, blocks);
}

pub fn quantize_q8_0_into_parallel(
    input: &[f32],
    n: usize,
    q8: &mut [u8],
    scales: &mut [f32],
    ith: usize,
    nth: usize,
) {
    let blocks = n / 32;
    let block_start = ith * blocks / nth;
    let block_end = (ith + 1) * blocks / nth;
    #[cfg(target_arch = "x86_64")]
    {
        if super::super::has_avx2_fma() {
            unsafe {
                quantize_q8_0_into_avx2_range(input, q8, scales, block_start, block_end);
                return;
            }
        }
    }
    quantize_q8_0_into_scalar_range(input, n, q8, scales, block_start, block_end);
}

pub(crate) fn quantize_q8_0_into_scalar_range(
    input: &[f32],
    n: usize,
    q8: &mut [u8],
    scales: &mut [f32],
    block_start: usize,
    block_end: usize,
) {
    for block in block_start..block_end {
        let values = &input[block * 32..(block + 1) * 32];
        let amax = values
            .iter()
            .fold(0.0f32, |current, value| current.max(value.abs()));
        let scale = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        scales[block] = super::super::f16_to_f32(super::super::f32_to_f16(scale));
        for lane in 0..32 {
            q8[block * 32 + lane] =
                (values[lane] * inverse).round().clamp(-128.0, 127.0) as i8 as u8;
        }
    }
    let _ = n;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn quantize_q8_0_into_neon_range(
    input: &[f32],
    n: usize,
    q8: &mut [u8],
    scales: &mut [f32],
    block_start: usize,
    block_end: usize,
) {
    use std::arch::aarch64::*;
    let _ = n;
    for b in block_start..block_end {
        let base = b * 32;
        let chunk = vld1q_f32(input.as_ptr().add(base));
        let chunk2 = vld1q_f32(input.as_ptr().add(base + 4));
        let chunk3 = vld1q_f32(input.as_ptr().add(base + 8));
        let chunk4 = vld1q_f32(input.as_ptr().add(base + 12));
        let chunk5 = vld1q_f32(input.as_ptr().add(base + 16));
        let chunk6 = vld1q_f32(input.as_ptr().add(base + 20));
        let chunk7 = vld1q_f32(input.as_ptr().add(base + 24));
        let chunk8 = vld1q_f32(input.as_ptr().add(base + 28));
        let max_abs = vmaxq_f32(
            vmaxq_f32(
                vmaxq_f32(vabsq_f32(chunk), vabsq_f32(chunk2)),
                vmaxq_f32(vabsq_f32(chunk3), vabsq_f32(chunk4)),
            ),
            vmaxq_f32(
                vmaxq_f32(vabsq_f32(chunk5), vabsq_f32(chunk6)),
                vmaxq_f32(vabsq_f32(chunk7), vabsq_f32(chunk8)),
            ),
        );
        let max_scalar = vmaxvq_f32(max_abs);
        let scale = max_scalar / 127.0;
        let inv_scale = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        scales[b] = super::super::f16_to_f32(super::super::f32_to_f16(scale));
        let v_inv = vdupq_n_f32(inv_scale);
        let q1 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q2 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk2, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q3 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk3, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q4 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk4, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q5 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk5, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q6 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk6, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q7 = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk7, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let q8v = vminq_f32(
            vmaxq_f32(vmulq_f32(chunk8, v_inv), vdupq_n_f32(-127.0)),
            vdupq_n_f32(127.0),
        );
        let i1 = vcvtnq_s32_f32(q1);
        let i2 = vcvtnq_s32_f32(q2);
        let i3 = vcvtnq_s32_f32(q3);
        let i4 = vcvtnq_s32_f32(q4);
        let i5 = vcvtnq_s32_f32(q5);
        let i6 = vcvtnq_s32_f32(q6);
        let i7 = vcvtnq_s32_f32(q7);
        let i8 = vcvtnq_s32_f32(q8v);
        let n1 = vminq_s32(vmaxq_s32(i1, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n2 = vminq_s32(vmaxq_s32(i2, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n3 = vminq_s32(vmaxq_s32(i3, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n4 = vminq_s32(vmaxq_s32(i4, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n5 = vminq_s32(vmaxq_s32(i5, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n6 = vminq_s32(vmaxq_s32(i6, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n7 = vminq_s32(vmaxq_s32(i7, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let n8 = vminq_s32(vmaxq_s32(i8, vdupq_n_s32(-127)), vdupq_n_s32(127));
        let b12 = vmovn_s16(vcombine_s16(vmovn_s32(n1), vmovn_s32(n2)));
        let b34 = vmovn_s16(vcombine_s16(vmovn_s32(n3), vmovn_s32(n4)));
        let b56 = vmovn_s16(vcombine_s16(vmovn_s32(n5), vmovn_s32(n6)));
        let b78 = vmovn_s16(vcombine_s16(vmovn_s32(n7), vmovn_s32(n8)));
        vst1q_s8(q8.as_mut_ptr().add(base).cast(), vcombine_s8(b12, b34));
        vst1q_s8(q8.as_mut_ptr().add(base + 16).cast(), vcombine_s8(b56, b78));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_0_into_avx2(input: &[f32], n: usize, q8: &mut [u8], scales: &mut [f32]) {
    let blocks = n / 32;
    quantize_q8_0_into_avx2_range(input, q8, scales, 0, blocks);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn quantize_q8_0_into_avx2_range(
    input: &[f32],
    q8: &mut [u8],
    scales: &mut [f32],
    b_start: usize,
    b_end: usize,
) {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0f32);
    for b in b_start..b_end {
        let ptr = input.as_ptr().add(b * 32);
        let v0 = _mm256_loadu_ps(ptr);
        let v1 = _mm256_loadu_ps(ptr.add(8));
        let v2 = _mm256_loadu_ps(ptr.add(16));
        let v3 = _mm256_loadu_ps(ptr.add(24));
        let a0 = _mm256_andnot_ps(sign_mask, v0);
        let a1 = _mm256_andnot_ps(sign_mask, v1);
        let a2 = _mm256_andnot_ps(sign_mask, v2);
        let a3 = _mm256_andnot_ps(sign_mask, v3);
        let m01 = _mm256_max_ps(a0, a1);
        let m23 = _mm256_max_ps(a2, a3);
        let m0123 = _mm256_max_ps(m01, m23);
        let hi = _mm256_extractf128_ps(m0123, 1);
        let lo = _mm256_castps256_ps128(m0123);
        let m128 = _mm_max_ps(hi, lo);
        let shuf = _mm_movehdup_ps(m128);
        let m2 = _mm_max_ps(m128, shuf);
        let m3 = _mm_movehl_ps(shuf, m2);
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, m3));
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let id = if amax == 0.0 { 0.0 } else { 127.0 / amax };
        scales[b] = super::super::f16_to_f32(super::super::f32_to_f16(d));
        let id_v = _mm256_set1_ps(id);
        let r0 = _mm256_round_ps(_mm256_mul_ps(v0, id_v), _MM_FROUND_TO_NEAREST_INT);
        let r1 = _mm256_round_ps(_mm256_mul_ps(v1, id_v), _MM_FROUND_TO_NEAREST_INT);
        let r2 = _mm256_round_ps(_mm256_mul_ps(v2, id_v), _MM_FROUND_TO_NEAREST_INT);
        let r3 = _mm256_round_ps(_mm256_mul_ps(v3, id_v), _MM_FROUND_TO_NEAREST_INT);
        let i0 = _mm256_cvtps_epi32(r0);
        let i1 = _mm256_cvtps_epi32(r1);
        let i2 = _mm256_cvtps_epi32(r2);
        let i3 = _mm256_cvtps_epi32(r3);
        let p01 = _mm256_packs_epi32(i0, i1);
        let p23 = _mm256_packs_epi32(i2, i3);
        let packed = _mm256_packs_epi16(p01, p23);
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let fixed = _mm256_permutevar8x32_epi32(packed, perm);
        _mm256_storeu_si256(q8.as_mut_ptr().add(b * 32) as *mut __m256i, fixed);
    }
}

pub fn quantize_q8_0(input: &[f32], n: usize) -> (Vec<u8>, Vec<f32>) {
    let blocks = n / 32;
    let mut q8 = vec![0u8; n];
    let mut scales = vec![0.0f32; blocks];
    quantize_q8_0_into(input, n, &mut q8, &mut scales);
    (q8, scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_0_arm_rounds_halfway_values_like_llama() {
        let mut input = [0.0f32; 32];
        input[0] = 127.0;
        input[1] = -32.5;
        input[2] = -22.5;

        let (q8, scales) = quantize_q8_0(&input, input.len());

        assert_eq!(scales, [1.0]);
        assert_eq!(q8[0] as i8, 127);
        assert_eq!(q8[1] as i8, -32);
        assert_eq!(q8[2] as i8, -22);
    }

    #[test]
    fn q8_0_quantizers_match_platform_rounding_and_reciprocal() {
        let mut input = [0.0f32; 64];
        input[..7].copy_from_slice(&[
            -127.0,
            127.0,
            -0.5,
            0.5,
            1.5,
            -1.5,
            f32::from_bits(0x3eff_ffff),
        ]);
        let reciprocal_boundary = [
            0x3f5a_427b,
            0x3e5a_aef9,
            0xbf13_3972,
            0x3dee_e602,
            0xbf40_b369,
            0xbf67_7e81,
            0xbe0d_f6c2,
            0xbf44_871f,
            0x3f4b_c359,
            0x3f3b_c99f,
            0x3f0b_f40d,
            0xbf3e_dd3e,
            0x3e55_876c,
            0xbe59_c776,
            0xbe94_1592,
            0xbf0e_2e14,
            0x3f47_2ac5,
            0x3edc_482b,
            0xbf02_087c,
            0x3e0d_e04a,
            0xbf7b_c73f,
            0xbecd_38c3,
            0x3f3c_de11,
            0x3f26_7059,
            0xbf7f_7978,
            0xbe01_f7b9,
            0x3e2c_9dca,
            0x3ed0_5017,
            0x3e82_4981,
            0xbc6c_5386,
            0xbf1b_f8c1,
            0xbcf3_bce0,
        ];
        for (value, bits) in input[32..].iter_mut().zip(reciprocal_boundary) {
            *value = f32::from_bits(bits);
        }

        let mut expected = [0i8; 64];
        expected[..7].copy_from_slice(&[-127, 127, -1, 1, 2, -2, 0]);
        expected[32..].copy_from_slice(&[
            109, 27, -73, 15, -96, -115, -18, -98, 101, 93, 70, -95, 27, -27, -37, -71, 99, 55,
            -65, 18, -125, -51, 94, 83, -127, -16, 21, 52, 32, -2, -78, -4,
        ]);
        let expected = expected.map(|value| value as u8);
        let mut expected_native = expected;
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            expected_native[2] = 0;
            expected_native[3] = 0;
            expected_native[32] = 108;
        }
        let expected_scales = [0x3f80_0000, 0x3c00_c000];
        let check = |q8: &[u8], scales: &[f32], expected: &[u8]| {
            assert_eq!(q8, expected);
            assert_eq!(
                scales
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected_scales
            );
        };

        let (q8, scales) = quantize_q8_0(&input, input.len());
        check(&q8, &scales, &expected_native);

        let mut q8 = [0xa5; 64];
        let mut scales = [f32::NAN; 2];
        for ith in 0..7 {
            quantize_q8_0_into_parallel(&input, input.len(), &mut q8, &mut scales, ith, 7);
        }
        #[cfg(target_arch = "x86_64")]
        check(&q8, &scales, &expected_native);
        #[cfg(not(target_arch = "x86_64"))]
        check(&q8, &scales, &expected);

        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() {
            let mut q8 = [0; 64];
            let mut scales = [0.0; 2];
            unsafe { quantize_q8_0_into_avx2(&input, input.len(), &mut q8, &mut scales) };
            check(&q8, &scales, &expected_native);
        }
    }

    /// The two rounding contracts are one quantum apart on the odd ties, and
    /// that is deliberate: ggml's scalar reference rounds halves away from
    /// zero (`roundf`) while its SIMD kernels round them to even
    /// (`_MM_FROUND_TO_NEAREST_INT` / `vcvtnq_s32_f32`), and the repository
    /// reproduces both sides rather than picking one.
    ///
    /// The consequence for the reader: `RMI_SCALAR=1` does **not** match the
    /// default SIMD path bit for bit wherever an activation lands exactly on
    /// a tie. The guard below pins that difference on one host, so the next
    /// reader does not have to rediscover it — and so nobody "fixes" it by
    /// unifying the rounding, which would break bit-equality with ggml's
    /// SIMD kernels.
    ///
    /// The other existing guard (`q8_0_quantizers_match_platform_rounding_and_reciprocal`)
    /// pins each path against a fixed expectation, but only ever exercises the
    /// native path of the host it runs on. This one compares the two paths
    /// side by side, which is the shape of the claim that actually needs
    /// protecting.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_0_scalar_and_simd_differ_by_one_quantum_on_the_odd_ties() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        // `amax = 127.0` makes the block scale exactly 1.0, so the quantized
        // value is the input itself and the ties below are exact ties.
        let mut input = [0.0f32; 32];
        input[0] = 127.0;
        input[1] = -0.5;
        input[2] = 0.5;
        input[3] = 1.5;
        input[4] = -1.5;

        let mut scalar_q8 = [0u8; 32];
        let mut scalar_scales = [0.0f32; 1];
        quantize_q8_0_into_scalar_range(
            &input,
            input.len(),
            &mut scalar_q8,
            &mut scalar_scales,
            0,
            1,
        );

        let mut simd_q8 = [0u8; 32];
        let mut simd_scales = [0.0f32; 1];
        unsafe { quantize_q8_0_into_avx2(&input, input.len(), &mut simd_q8, &mut simd_scales) };

        assert_eq!(scalar_scales[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(simd_scales[0].to_bits(), 1.0f32.to_bits());

        // ggml's scalar contract: halves go away from zero.
        assert_eq!(scalar_q8[1] as i8, -1);
        assert_eq!(scalar_q8[2] as i8, 1);
        // ggml's SIMD contract: halves go to even.
        assert_eq!(simd_q8[1] as i8, 0);
        assert_eq!(simd_q8[2] as i8, 0);
        // The even ties are the same on both sides.
        assert_eq!(scalar_q8[3] as i8, 2);
        assert_eq!(simd_q8[3] as i8, 2);
        assert_eq!(scalar_q8[4] as i8, -2);
        assert_eq!(simd_q8[4] as i8, -2);

        // The difference is one quantum, and it is only at the odd ties.
        for (lane, (scalar, simd)) in scalar_q8.iter().zip(simd_q8.iter()).enumerate().skip(1) {
            let delta = (*scalar as i8 as i32 - *simd as i8 as i32).abs();
            if lane == 1 || lane == 2 {
                assert_eq!(delta, 1, "lane {lane}: scalar {scalar} simd {simd}");
            } else {
                assert_eq!(delta, 0, "lane {lane}: scalar {scalar} simd {simd}");
            }
        }
    }
}
