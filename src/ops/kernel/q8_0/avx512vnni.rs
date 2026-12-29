//! Q8_0 AVX-512 VNNI (x86_64, zmm) matmul kernels.
//!
//! Selected by `dispatch::matmul_q8_0_quantized_range` when the host has
//! AVX-512F, AVX-512BW and AVX-512 VNNI (`vpdpbusd` on zmm). The block
//! arithmetic is the same as `avx2.rs` / `avxvnni.rs`; the zmm kernel packs
//! two weight rows into the two 256-bit halves of one 512-bit register, so
//! `_mm512_dpbusd_epi32` computes the per-block int32 dot of both rows in
//! one instruction (64 int8 products, 16 int32 lanes: 8 per row).
//!
//! Each row's 8 int32 lanes are converted to f32, scaled by that row's
//! block scale, and accumulated in block order with `vfmadd231ps` -- the
//! same per-lane chain as the AVX2 kernel -- so the two paths are
//! bit-identical. The sign fixup stays: `vpdpbusd` multiplies unsigned
//! bytes by signed bytes, and Q8_0 stores signed weights and activations.
//!
//! `_mm512_dpbssd_epi32` (signed×signed, no sign fixup) is AVX-VNNI-INT8,
//! a different CPUID bit (`avxvnniint8`) that neither this kernel's gate
//! nor the Sapphire Rapids dev box has.

#![cfg(target_arch = "x86_64")]

use crate::ops::hsum_ps;

/// AVX-512 VNNI Q8_0 × Q8_0 matmul over a row range (prequantized input).
///
/// Tiles rows in groups of 8: four zmm accumulators, each holding two rows
/// (low / high 256-bit halves), so one `_mm512_dpbusd_epi32` does the
/// per-block int32 dot of two rows at once and four independent accumulator
/// chains keep the FMA latency covered. Trailing rows (up to 7) fall back to
/// the AVX2 kernel for the same range.
///
/// # Safety
/// The caller must verify AVX2, FMA, F16C, AVX-512F, AVX-512BW and
/// AVX-512 VNNI support.
#[inline(never)]
#[target_feature(enable = "avx2,fma,f16c,avx512f,avx512bw,avx512vnni")]
pub unsafe fn matmul_q8_0_vs_q8_0_avx512vnni(
    weight: &[u8],
    input_q8: &[u8],
    input_scales: &[f32],
    output: &mut [f32],
    n_in: usize,
    row_start: usize,
    row_end: usize,
) {
    use std::arch::x86_64::*;

    let blocks_per_row = n_in / 32;
    let row_stride = blocks_per_row * 34;
    let n_rows = row_end - row_start;
    let w_ptr = weight.as_ptr();
    let sc_ptr = input_scales.as_ptr();
    let qy_ptr = input_q8.as_ptr();
    let out_ptr = output.as_mut_ptr();

    let full8 = n_rows / 8;
    for tile in 0..full8 {
        let r0 = row_start + tile * 8;
        let off0 = r0 * row_stride;
        let off1 = (r0 + 1) * row_stride;
        let off2 = (r0 + 2) * row_stride;
        let off3 = (r0 + 3) * row_stride;
        let off4 = (r0 + 4) * row_stride;
        let off5 = (r0 + 5) * row_stride;
        let off6 = (r0 + 6) * row_stride;
        let off7 = (r0 + 7) * row_stride;
        let mut acc01 = _mm512_setzero_ps();
        let mut acc23 = _mm512_setzero_ps();
        let mut acc45 = _mm512_setzero_ps();
        let mut acc67 = _mm512_setzero_ps();
        for b in 0..blocks_per_row {
            let q256 = _mm256_loadu_si256(qy_ptr.add(b * 32) as *const __m256i);
            let q = _mm512_inserti64x4(_mm512_castsi256_si512(q256), q256, 1);
            let bd = *sc_ptr.add(b);

            let p0 = w_ptr.add(off0 + b * 34);
            let p1 = w_ptr.add(off1 + b * 34);
            let p2 = w_ptr.add(off2 + b * 34);
            let p3 = w_ptr.add(off3 + b * 34);
            let p4 = w_ptr.add(off4 + b * 34);
            let p5 = w_ptr.add(off5 + b * 34);
            let p6 = w_ptr.add(off6 + b * 34);
            let p7 = w_ptr.add(off7 + b * 34);

            let a0_d = std::ptr::read_unaligned(p0 as *const u16);
            let a1_d = std::ptr::read_unaligned(p1 as *const u16);
            let a2_d = std::ptr::read_unaligned(p2 as *const u16);
            let a3_d = std::ptr::read_unaligned(p3 as *const u16);
            let a4_d = std::ptr::read_unaligned(p4 as *const u16);
            let a5_d = std::ptr::read_unaligned(p5 as *const u16);
            let a6_d = std::ptr::read_unaligned(p6 as *const u16);
            let a7_d = std::ptr::read_unaligned(p7 as *const u16);

            let scales8 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_set_epi16(
                    a7_d as i16,
                    a6_d as i16,
                    a5_d as i16,
                    a4_d as i16,
                    a3_d as i16,
                    a2_d as i16,
                    a1_d as i16,
                    a0_d as i16,
                )),
                _mm256_set1_ps(bd),
            );
            let slo = _mm256_castps256_ps128(scales8);
            let shi = _mm256_extractf128_ps(scales8, 1);
            let s01 = _mm512_castsi512_ps(_mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_broadcastss_ps(slo))),
                _mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(slo, slo, 0x55))),
                1,
            ));
            let s23 = _mm512_castsi512_ps(_mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(
                    slo, slo, 0xAA,
                )))),
                _mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(slo, slo, 0xFF))),
                1,
            ));
            let s45 = _mm512_castsi512_ps(_mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_broadcastss_ps(shi))),
                _mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(shi, shi, 0x55))),
                1,
            ));
            let s67 = _mm512_castsi512_ps(_mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(
                    shi, shi, 0xAA,
                )))),
                _mm256_castps_si256(_mm256_broadcastss_ps(_mm_shuffle_ps(shi, shi, 0xFF))),
                1,
            ));

            // `vpdpbusd` is unsigned×signed: take |a| as the unsigned side
            // and flip q's sign wherever a is negative (the AVX-512 port of
            // the AVX2 `sign_epi8` fixup). Q8_0 values are clamped to ±127,
            // so |a| never hits the -128 saturation corner.
            let zero = _mm512_setzero_si512();
            let neg_q = _mm512_sub_epi8(zero, q);
            macro_rules! pair {
                ($acc:ident, $pa:expr, $pb:expr, $sc:expr) => {{
                    let a = _mm512_inserti64x4(
                        _mm512_castsi256_si512(_mm256_loadu_si256($pa.add(2) as *const __m256i)),
                        _mm256_loadu_si256($pb.add(2) as *const __m256i),
                        1,
                    );
                    let ax = _mm512_abs_epi8(a);
                    let neg = _mm512_cmpgt_epi8_mask(zero, a);
                    let sy = _mm512_mask_mov_epi8(q, neg, neg_q);
                    let dot = _mm512_dpbusd_epi32(zero, ax, sy);
                    $acc = _mm512_fmadd_ps($sc, _mm512_cvtepi32_ps(dot), $acc);
                }};
            }
            pair!(acc01, p0, p1, s01);
            pair!(acc23, p2, p3, s23);
            pair!(acc45, p4, p5, s45);
            pair!(acc67, p6, p7, s67);
        }
        let base_out = tile * 8;
        *out_ptr.add(base_out) = hsum_ps(_mm512_castps512_ps256(acc01));
        *out_ptr.add(base_out + 1) = hsum_ps(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(
            _mm512_castps_si512(acc01),
            1,
        )));
        *out_ptr.add(base_out + 2) = hsum_ps(_mm512_castps512_ps256(acc23));
        *out_ptr.add(base_out + 3) = hsum_ps(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(
            _mm512_castps_si512(acc23),
            1,
        )));
        *out_ptr.add(base_out + 4) = hsum_ps(_mm512_castps512_ps256(acc45));
        *out_ptr.add(base_out + 5) = hsum_ps(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(
            _mm512_castps_si512(acc45),
            1,
        )));
        *out_ptr.add(base_out + 6) = hsum_ps(_mm512_castps512_ps256(acc67));
        *out_ptr.add(base_out + 7) = hsum_ps(_mm256_castsi256_ps(_mm512_extracti64x4_epi64(
            _mm512_castps_si512(acc67),
            1,
        )));
    }

    if full8 * 8 < n_rows {
        let tail = full8 * 8;
        super::avx2::matmul_q8_0_vs_q8_0_avx2(
            weight,
            input_q8,
            input_scales,
            &mut output[tail..],
            n_in,
            row_start + tail,
            row_end,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kernel::q8_0::avx2::matmul_q8_0_vs_q8_0_avx2;
    use crate::ops::kernel::q8_0::scalar::matmul_q8_0_quantized_scalar_range;

    fn available() -> bool {
        crate::ops::has_avx512_vnni()
            && crate::ops::has_avx512bw()
            && crate::ops::has_avx512_fma()
            && crate::ops::has_avx2_fma()
            && crate::ops::has_f16c()
    }

    fn q8_uniform_block(weight: i8, scale: f32) -> Vec<u8> {
        let mut v = Vec::with_capacity(34);
        let s = crate::ops::f32_to_f16(scale).to_le_bytes();
        v.extend_from_slice(&s);
        for _ in 0..32 {
            v.push(weight as u8);
        }
        v
    }

    fn assert_matches_reference(label: &str, weight: &[u8], q8: &[u8], scales: &[f32]) {
        if !available() {
            return;
        }
        let n_in = q8.len();
        let n_out = weight.len() / (n_in / 32 * 34);
        let mut avx512_out = vec![0.0f32; n_out];
        let mut scalar_out = vec![0.0f32; n_out];
        unsafe {
            matmul_q8_0_vs_q8_0_avx512vnni(weight, q8, scales, &mut avx512_out, n_in, 0, n_out);
        }
        matmul_q8_0_quantized_scalar_range(weight, q8, scales, &mut scalar_out, n_in, 0, n_out);

        // The per-block int32 dot is exact on both SIMD paths, and the
        // f32 FMA chain is per lane in block order on both, so AVX-512 VNNI
        // and AVX2 must agree bit-for-bit.
        let mut avx2_out = vec![0.0f32; n_out];
        unsafe {
            matmul_q8_0_vs_q8_0_avx2(weight, q8, scales, &mut avx2_out, n_in, 0, n_out);
        }
        for (i, (a, b)) in avx512_out.iter().zip(avx2_out.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "[{label}] row {i}: avx512vnni {a} vs avx2 {b}"
            );
        }

        let max_diff = avx512_out
            .iter()
            .zip(scalar_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_scalar = scalar_out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let rel = if max_scalar > 1e-3 {
            max_diff / max_scalar
        } else {
            max_diff
        };
        assert!(
            rel < 1e-3,
            "{label} AVX-512 VNNI diverged from scalar: max_diff={} rel={}",
            max_diff,
            rel
        );
    }

    #[test]
    fn q8_0_avx512vnni_matches_scalar_q8_dots() {
        let n_rows = 8;
        let n_blocks = 16;
        let mut weight = Vec::new();
        for r in 0..n_rows {
            for b in 0..n_blocks {
                let val: i8 = ((r * n_blocks + b) % 127) as i8 + 1;
                weight.extend(q8_uniform_block(val, 0.5));
            }
        }
        let q8: Vec<u8> = (0..(n_blocks * 32))
            .map(|i| ((i as i8).wrapping_rem(127) + 1) as u8)
            .collect();
        let scales: Vec<f32> = (0..n_blocks).map(|i| 0.01 + (i as f32) * 0.001).collect();
        assert_matches_reference("q8_0-avx512vnni-uniform-8x16", &weight, &q8, &scales);
    }

    #[test]
    fn q8_0_avx512vnni_matches_scalar_extreme_values() {
        let n_rows = 5;
        let n_blocks = 4;
        let mut weight = Vec::new();
        for r in 0..n_rows {
            for b in 0..n_blocks {
                let val: i8 = match (r + b) % 4 {
                    0 => -127,
                    1 => 127,
                    2 => -1,
                    _ => 64,
                };
                weight.extend(q8_uniform_block(val, 0.5));
            }
        }
        let q8: Vec<u8> = (0..(n_blocks * 32))
            .map(|i| {
                let v = match i % 4 {
                    0 => -127i8,
                    1 => 127,
                    2 => -1,
                    _ => -64,
                };
                v as u8
            })
            .collect();
        let scales: Vec<f32> = (0..n_blocks).map(|i| 0.01 + (i as f32) * 0.001).collect();
        assert_matches_reference("q8_0-avx512vnni-extremes", &weight, &q8, &scales);
    }

    #[test]
    fn q8_0_avx512vnni_handles_row_offsets_and_tails() {
        // Row range offset (not aligned to the 4-row tile): the output slice
        // only holds row_start..row_end.
        if !available() {
            return;
        }
        let n_in = 128;
        let n_out = 11;
        let blocks = n_in / 32;
        let mut weight = Vec::new();
        for r in 0..n_out {
            for b in 0..blocks {
                let val: i8 = (((r + 1) * (b + 2)) % 127) as i8 + 1;
                weight.extend(q8_uniform_block(val, 0.25));
            }
        }
        let q8: Vec<u8> = (0..n_in)
            .map(|i| ((i as i8).wrapping_rem(127) + 1) as u8)
            .collect();
        let scales: Vec<f32> = (0..blocks).map(|i| 0.01 + (i as f32) * 0.001).collect();
        for (start, end) in [(0, 11), (1, 6), (2, 10), (3, 11), (5, 11)] {
            let mut got = vec![0.0f32; end - start];
            let mut expected = vec![0.0f32; end - start];
            unsafe {
                matmul_q8_0_vs_q8_0_avx512vnni(&weight, &q8, &scales, &mut got, n_in, start, end);
                matmul_q8_0_vs_q8_0_avx2(&weight, &q8, &scales, &mut expected, n_in, start, end);
            }
            for (i, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "range {start}..{end} index {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn q8_0_avx512vnni_matches_scalar_real_model() {
        if !available() {
            return;
        }
        // cargo test runs from the package root; CI layouts may mount the
        // models one level up instead.
        let loader = [
            "models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
            "../models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf",
        ]
        .iter()
        .find_map(|path| crate::core::loader::GGUFLoader::from_file(path).ok());
        let loader = match loader {
            Some(l) => l,
            None => return,
        };
        let tensor = loader
            .tensors()
            .iter()
            .find(|t| {
                t.name == "blk.0.attn_q.weight"
                    && t.ggml_type == crate::core::tensor::GGMLType::Q8_0
            })
            .expect("blk.0.attn_q.weight Q8_0 not found");
        let weight = loader.tensor_slice(&tensor.name).unwrap();
        let n_in = tensor.dims[0] as usize;
        let n_out = tensor.dims[1] as usize;
        let blocks = n_in / 32;
        // Stay inside the Q8_0 contract (|q| ≤ 127).
        let q8: Vec<u8> = (0..blocks * 32)
            .map(|i| (i as i8 as i16).clamp(-127, 127) as i8 as u8)
            .collect();
        let scales: Vec<f32> = (0..blocks).map(|b| 0.01 + (b as f32) * 0.001).collect();
        assert_matches_reference("q8_0-avx512vnni-model-blk0-attnq", &weight, &q8, &scales);
    }

    /// Perf probe (explicit run): zmm VNNI vs ymm VNNI vs AVX2 on a Qwen3
    /// decoder-shaped Q8_0 matmul. Run with `--profile release`; the
    /// release-fast numbers are only comparable to each other.
    #[test]
    #[ignore]
    fn avx512vnni_vs_avx2_perf_probe() {
        if !available() {
            return;
        }
        for (n_in, n_out) in [
            (512usize, 512usize),
            (1024, 512),
            (1024, 2048),
            (2048, 1024),
            (3072, 1024),
        ] {
            let blocks = n_in / 32;
            let mut weight = Vec::with_capacity(n_out * blocks * 34);
            for r in 0..n_out {
                for b in 0..blocks {
                    let val: i8 = (((r * 7 + b * 13) % 127) as i8) - 63;
                    weight.extend(q8_uniform_block(val, 0.125));
                }
            }
            let q8: Vec<u8> = (0..n_in)
                .map(|i| ((i as i8).wrapping_rem(127) - 63) as u8)
                .collect();
            let scales: Vec<f32> = (0..blocks).map(|i| 0.01 + (i as f32) * 0.001).collect();
            let mut out_avx2 = vec![0.0f32; n_out];
            let mut out_vnni = vec![0.0f32; n_out];
            let mut out_zmm = vec![0.0f32; n_out];
            unsafe {
                matmul_q8_0_vs_q8_0_avx2(&weight, &q8, &scales, &mut out_avx2, n_in, 0, n_out);
                if crate::ops::has_avxvnni() {
                    crate::ops::kernel::q8_0::avxvnni::matmul_q8_0_vs_q8_0_avxvnni(
                        &weight,
                        &q8,
                        &scales,
                        &mut out_vnni,
                        n_in,
                        0,
                        n_out,
                    );
                }
                matmul_q8_0_vs_q8_0_avx512vnni(&weight, &q8, &scales, &mut out_zmm, n_in, 0, n_out);
            }
            for (i, (a, b)) in out_avx2.iter().zip(out_zmm.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "row {i}: {a} vs {b}");
            }
            let repeats = 50usize;
            let mut times = Vec::new();
            for which in ["avx2", "vnni", "zmm"] {
                let start = std::time::Instant::now();
                for _ in 0..repeats {
                    unsafe {
                        match which {
                            "avx2" => matmul_q8_0_vs_q8_0_avx2(
                                std::hint::black_box(&weight),
                                std::hint::black_box(&q8),
                                std::hint::black_box(&scales),
                                std::hint::black_box(&mut out_avx2),
                                n_in,
                                0,
                                n_out,
                            ),
                            "vnni" => {
                                crate::ops::kernel::q8_0::avxvnni::matmul_q8_0_vs_q8_0_avxvnni(
                                    std::hint::black_box(&weight),
                                    std::hint::black_box(&q8),
                                    std::hint::black_box(&scales),
                                    std::hint::black_box(&mut out_vnni),
                                    n_in,
                                    0,
                                    n_out,
                                )
                            }
                            _ => matmul_q8_0_vs_q8_0_avx512vnni(
                                std::hint::black_box(&weight),
                                std::hint::black_box(&q8),
                                std::hint::black_box(&scales),
                                std::hint::black_box(&mut out_zmm),
                                n_in,
                                0,
                                n_out,
                            ),
                        }
                    }
                }
                times.push(start.elapsed().as_secs_f64() * 1000.0 / repeats as f64);
            }
            eprintln!(
                "Q8_0 {n_in}x{n_out}: avx2 {:.3} ms, vnni(ymm) {:.3} ms, avx512vnni(zmm) {:.3} ms; zmm/avx2 = {:.2}x",
                times[0], times[1], times[2], times[0] / times[2]
            );
        }
    }
}
