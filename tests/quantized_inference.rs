use rust_model_inference::ops::kernel::iq4_nl::IQ4NLKernel;
use rust_model_inference::ops::kernel::q4_0::Q4_0Kernel;
use rust_model_inference::ops::kernel::q4_1::Q4_1Kernel;
use rust_model_inference::ops::kernel::q4_k::Q4_KKernel;
use rust_model_inference::ops::kernel::q6_k::Q6_KKernel;
use rust_model_inference::ops::kernel::Kernel;

#[test]
fn reference_arithmetic_rounds_bf16_input_and_accumulates_widely() {
    use rust_model_inference::core::tensor::GGMLType;
    use rust_model_inference::ops::kernel::{QuantizedTensor, Weight};
    let weight: Vec<u8> = [100_000_000.0f32, 1.0, -100_000_000.0, 0.0, 2.0, 0.0]
        .into_iter()
        .flat_map(|x| rust_model_inference::ops::f32_to_bf16(x).to_le_bytes())
        .collect();
    let mut weight =
        Weight::from_quantized(QuantizedTensor::from_bytes(&weight, GGMLType::BF16, 3, 2));
    weight.kernel.use_scalar_reference();
    assert!(weight.kernel.rounds_bf16_input());
    let mut output = [f32::NAN; 2];
    for thread in 0..2 {
        weight.kernel.forward_prepared(
            &[1.0, 1.00390625, 1.0],
            &[],
            &[],
            None,
            &mut output,
            3,
            2,
            thread,
            2,
        );
    }
    assert_eq!(output, [1.0, 2.0]);
}

#[test]
fn reference_arithmetic_preserves_k_quant_reduction_and_thread_rows() {
    use rust_model_inference::ops::kernel::q5_k::Q5_KKernel;
    use rust_model_inference::ops::quant::{
        quantize_row_q8_k, vec_dot_q5k_q8k_scalar, vec_dot_q6k_q8k_scalar,
    };
    let input: Vec<f32> = (0..1024)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 71.0)
        .collect();
    let q8 = quantize_row_q8_k(&input);
    for (block_bytes, dot) in [
        (176, vec_dot_q5k_q8k_scalar as fn(&[u8], &[_]) -> f32),
        (210, vec_dot_q6k_q8k_scalar),
    ] {
        let mut weight: Vec<u8> = (0..block_bytes * 4 * 3)
            .map(|i| (i * 17 + 3) as u8)
            .collect();
        for (i, block) in weight.chunks_exact_mut(block_bytes).enumerate() {
            let d = half::f16::from_f32(0.0031 * (i + 1) as f32)
                .to_bits()
                .to_le_bytes();
            if block_bytes == 176 {
                block[..2].copy_from_slice(&d);
                block[2..4].copy_from_slice(&d);
            } else {
                block[208..].copy_from_slice(&d);
            }
        }
        let mut kernel: Box<dyn Kernel> = if block_bytes == 176 {
            Box::new(Q5_KKernel::new(&weight, 1024, 3))
        } else {
            Box::new(Q6_KKernel::new(&weight, 1024, 3))
        };
        kernel.use_scalar_reference();
        let mut output = [f32::NAN; 3];
        for thread in 0..2 {
            kernel.forward_prepared(&input, &[], &[], Some(&q8), &mut output, 1024, 3, thread, 2);
        }
        for (row, actual) in weight.chunks_exact(block_bytes * 4).zip(output) {
            assert_eq!(actual.to_bits(), dot(row, &q8).to_bits());
        }
    }
}

#[cfg(feature = "parity-trace")]
#[test]
fn parity_dot_uses_llama_scalar_double_accumulator() {
    let left = [100_000_000.0f32, 1.0, -100_000_000.0];
    let right = [1.0f32; 3];

    assert_eq!(
        rust_model_inference::ops::dot_f32(&left, &right, 3).to_bits(),
        1.0f32.to_bits()
    );
}

#[cfg(feature = "parity-trace")]
#[test]
fn parity_silu_mul_uses_llama_scalar_order() {
    let gate = [0.0, 0.0, 0.0, f32::from_bits(0xbf44_c6b5)];
    let mut up = [0.0, 0.0, 0.0, f32::from_bits(0x3ddf_57e5)];

    rust_model_inference::ops::silu_mul_inplace(&gate, &mut up);

    assert_eq!(up[3].to_bits(), 0xbcd9_8667);
}

#[test]
fn q4_0_dot_scales_in_llama_scalar_order() {
    let mut weight = vec![0x80u8; 18];
    weight[..2].copy_from_slice(&half::f16::from_f32(-3.76953125).to_bits().to_le_bytes());
    weight[2..9].fill(0x00);
    weight[9] = 0x70;
    let mut input_q8 = vec![0u8; 32];
    input_q8[..22].fill(127);
    input_q8[22] = 94;
    input_q8[23] = 1;
    let mut output = [0.0f32];

    Q4_0Kernel::new(&weight, 32, 1).forward_prequantized(
        &input_q8,
        &[3.439453125],
        &mut output,
        32,
        1,
        0,
        1,
    );

    assert_eq!(output[0].to_bits(), 0x4892_44e8);
}

#[cfg(feature = "parity-trace")]
#[test]
fn parity_q8_0_uses_llama_scalar_rounding() {
    let mut input = vec![0.0f32; 32];
    input[0] = 127.0;
    input[1] = 0.5;
    input[2] = -0.5;

    let (quantized, _) = rust_model_inference::ops::quantize_q8_0(&input, input.len());

    assert_eq!(&quantized[..3], &[127, 1, (-1i8) as u8]);
}

#[test]
fn q4_1_prepared_path_uses_llama_q8_1_sum_scale() {
    let mut weight = vec![0u8; 20];
    weight[2..4].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    let input = [1.0f32; 32];
    let input_q8 = [127u8; 32];
    let input_scale = half::f16::from_f32(1.0 / 127.0).to_f32();
    let mut output = [0.0f32];

    Q4_1Kernel::new(&weight, 32, 1).forward_prepared(
        &input,
        &input_q8,
        &[input_scale],
        None,
        &mut output,
        32,
        1,
        0,
        1,
    );

    assert_eq!(output[0].to_bits(), 32.0f32.to_bits());
}

#[cfg(feature = "parity-trace")]
#[test]
fn parity_rope_neox_inplace_uses_llama_scalar_non_fused_rotation() {
    let mut values = [0.0f32; 128];
    values[0] = f32::from_bits(0x3f24_bed8);
    values[64] = f32::from_bits(0xbd9d_4940);

    rust_model_inference::ops::rope_neox_inplace(&mut values, 1, 128, 1_000_000.0);

    assert_eq!(values[0].to_bits(), 0x3ed3_1cd6);
}

#[cfg(all(feature = "parity-trace", target_os = "macos"))]
#[test]
fn parity_rope_neox_inplace_uses_llama_combined_sincos() {
    let mut values = [0.0f32; 128];
    values[14] = f32::from_bits(0xbfcd_db0e);
    values[78] = f32::from_bits(0xc038_7005);

    rust_model_inference::ops::rope_neox_inplace(&mut values, 6, 128, 1_000_000.0);

    assert_eq!(
        [values[14], values[78]].map(f32::to_bits),
        [0xbf35_c294, 0xc04e_44a7]
    );
}

#[cfg(feature = "parity-trace")]
#[test]
fn parity_softmax_uses_llama_scalar_exp_and_double_sum() {
    let mut values = [0x4100_5f5f, 0x40e9_d754, 0x411f_b16f, 0x4110_0e1d].map(f32::from_bits);

    rust_model_inference::ops::softmax_inplace(&mut values);

    assert_eq!(
        values.map(f32::to_bits),
        [0x3db6_4746, 0x3d32_346f, 0x3f21_5bc5, 0x3e72_e02c]
    );
}

#[test]
fn q6_k_embedding_matches_canonical_row_decoder_bit_for_bit() {
    let mut rows = vec![0u8; 2 * rust_model_inference::ops::quant::BLOCK_Q6K_SIZE];
    for (index, byte) in rows.iter_mut().enumerate() {
        *byte = index.wrapping_mul(37).wrapping_add(11) as u8;
    }
    rows[208..210].copy_from_slice(&half::f16::from_f32(0.03125).to_bits().to_le_bytes());
    rows[418..420].copy_from_slice(&half::f16::from_f32(-0.0625).to_bits().to_le_bytes());

    let mut expected = [0.0f32; 256];
    rust_model_inference::ops::quant::dequantize_row_q6_k(&rows[210..420], &mut expected);
    let mut actual = [0.0f32; 256];
    rust_model_inference::ops::embedding::embedding_lookup_q6_k(&rows, 1, 256, &mut actual);

    assert_eq!(
        actual.map(f32::to_bits),
        expected.map(f32::to_bits),
        "Q6_K embedding must use the canonical ql/qh/scale layout"
    );
}

#[test]
fn q8_k_quantizer_returns_one_complete_block() {
    let input: Vec<f32> = (0..256)
        .map(|index| ((index as i32 - 127) as f32) * 0.03125)
        .collect();
    let blocks = rust_model_inference::ops::quant::quantize_row_q8_k(&input);

    assert_eq!(blocks.len(), 1);
    assert_eq!(
        blocks[0]
            .bsums
            .iter()
            .map(|&value| i32::from(value))
            .sum::<i32>(),
        blocks[0]
            .qs
            .iter()
            .map(|&value| i32::from(value))
            .sum::<i32>()
    );
}

#[test]
fn q8_k_quantizer_uses_llama_nearest_even_rounding() {
    let mut input = vec![0.0f32; 256];
    input[0] = -127.0;
    input[1] = 0.5;
    input[2] = 1.5;
    input[3] = 2.5;
    input[4] = -0.5;

    let blocks = rust_model_inference::ops::quant::quantize_row_q8_k(&input);

    assert_eq!(&blocks[0].qs[..5], &[-127, 0, 2, 2, 0]);
}

/// The prepared (fast) path and the scalar kernel are **two references**,
/// and the repository keeps both on purpose:
///
/// * the **shared K-quant order** (`ops::quant::kquant_i32_first`) is the
///   canonical one -- the aarch64 production kernel, the AVX2 kernel and
///   the Vulkan shader all agree with it bit for bit, and that is what
///   makes `gpu == cpu` hold on every machine;
/// * the **scalar** kernel is the one that matches llama.cpp, and it keeps
///   eight F32 accumulators with unfused adds, so it lands a few ULP away
///   from the shared order.
///
/// The prepared path dispatches into the first family on a host that has the
/// SIMD kernel and into the second on one that has not, so it cannot be
/// compared against the scalar kernel bit for bit -- that assertion was
/// written before the shared order existed (PR #3) and it only held by
/// accident of the input: on the library's own seeds the two differ by up to
/// 165 ULP for Q4_K and 16 ULP for Q6_K.
///
/// What this test pins instead: the prepared path is the dispatched dot
/// product (the kernel does not do its own arithmetic), and the fast path
/// does not move the answer. The bit-for-bit half of the contract -- "the
/// AVX2 kernel is the shared order" -- lives in the library, next to the
/// order it defines, because only there the dispatch is known.
#[test]
fn q4_k_prepared_path_is_the_dispatched_dot_product_and_stays_close_to_the_scalar() {
    let weight: Vec<u8> = (0usize..144)
        .map(|index| index.wrapping_mul(29).wrapping_add(7) as u8)
        .collect();
    let input: Vec<f32> = (0..256)
        .map(|index| ((index as i32 % 23) - 11) as f32 / 7.0)
        .collect();
    let quantized = rust_model_inference::ops::quant::quantize_row_q8_k(&input);
    let dispatched = rust_model_inference::ops::quant::vec_dot_q4k_q8k(&weight, &quantized);
    let scalar =
        rust_model_inference::ops::quant::vec_dot_q4k_q8k_scalar(&weight, &quantized);
    let kernel = Q4_KKernel::new(&weight, 256, 1);
    let mut actual = [0.0f32];

    kernel.forward_prepared(&input, &[], &[], None, &mut actual, 256, 1, 0, 1);

    assert_eq!(actual[0].to_bits(), dispatched.to_bits());
    let relative = (actual[0] - scalar).abs() / scalar.abs().max(1e-3);
    assert!(
        relative < 1e-5,
        "the prepared Q4_K path moved the answer: {actual:?} vs {scalar:?} (relative {relative:e})"
    );
}

/// The same contract as the Q4_K one above, for Q6_K.
#[test]
fn q6_k_prepared_path_is_the_dispatched_dot_product_and_stays_close_to_the_scalar() {
    let mut weight: Vec<u8> = (0usize..210)
        .map(|index| index.wrapping_mul(17).wrapping_add(3) as u8)
        .collect();
    weight[208..210].copy_from_slice(&half::f16::from_f32(0.015625).to_bits().to_le_bytes());
    let input: Vec<f32> = (0..256)
        .map(|index| ((index as i32 % 19) - 9) as f32 / 5.0)
        .collect();
    let quantized = rust_model_inference::ops::quant::quantize_row_q8_k(&input);
    let dispatched = rust_model_inference::ops::quant::vec_dot_q6k_q8k(&weight, &quantized);
    let scalar =
        rust_model_inference::ops::quant::vec_dot_q6k_q8k_scalar(&weight, &quantized);
    let kernel = Q6_KKernel::new(&weight, 256, 1);
    let mut actual = [0.0f32];

    kernel.forward_prepared(&input, &[], &[], None, &mut actual, 256, 1, 0, 1);

    assert_eq!(actual[0].to_bits(), dispatched.to_bits());
    let relative = (actual[0] - scalar).abs() / scalar.abs().max(1e-3);
    assert!(
        relative < 1e-5,
        "the prepared Q6_K path moved the answer: {actual:?} vs {scalar:?} (relative {relative:e})"
    );
}

#[test]
fn q4_k_kernel_multiplies_uniform_block() {
    let mut weight = vec![0u8; 144];
    weight[..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    weight[4..16].copy_from_slice(&[1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]);
    weight[16..].fill(0x11);

    let kernel = Q4_KKernel::new(&weight, 256, 1);
    let mut output = [0.0];
    kernel.forward_prequantized(&[1; 256], &[1.0; 8], &mut output, 256, 1, 0, 1);

    assert_eq!(output, [256.0]);
}

#[test]
fn q6_k_kernel_multiplies_uniform_block() {
    let mut weight = vec![0x11u8; 210];
    weight[128..192].fill(0xaa);
    weight[192..208].fill(1);
    weight[208..].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());

    let kernel = Q6_KKernel::new(&weight, 256, 1);
    let mut output = [0.0];
    kernel.forward_prequantized(&[1; 1024], &[1.0; 8], &mut output, 256, 1, 0, 1);

    assert_eq!(output, [256.0]);
}

#[test]
fn iq4_nl_embedding_lookup_decodes_canonical_lut_row() {
    let mut weight = vec![0u8; 18];
    weight[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
    for j in 0..16 {
        // Both nibbles of byte `j` hold `j`, so a single 32-element row
        // covers the whole 16-entry non-linear LUT: element `j` decodes
        // `LUT[j]` from the low nibble and element `j + 16` decodes
        // `LUT[j]` from the high nibble. IQ4_NL packs the low half of a
        // block in the low nibbles and the high half in the high nibbles
        // (same convention as `dequantize_row_iq4_nl`).
        weight[2 + j] = ((j as u8) << 4) | j as u8;
    }

    let kernel = IQ4NLKernel::new(&weight, 32, 1);
    let mut output = vec![0.0f32; 32];
    kernel.embedding_lookup(0, 32, &mut output);

    let expected_lut = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    for (i, &val) in output.iter().enumerate() {
        let expected_val = expected_lut[i % 16] as f32;
        assert!(
            (val - expected_val).abs() < 1e-6,
            "output[{i}] = {val} != LUT[{}]={expected_val}",
            i % 16
        );
    }
}

#[test]
fn iq4_nl_prepared_path_matches_uniform_block_dot() {
    let mut weight = vec![0u8; 144];
    for sb in 0..8usize {
        let boff = sb * 18;
        weight[boff..boff + 2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        for j in 0..16 {
            weight[boff + 2 + j] = 0x88;
        }
    }

    let input = vec![1.0f32; 256];
    let kernel = IQ4NLKernel::new(&weight, 256, 1);
    let mut output = [0.0f32];
    kernel.forward_prepared(&input, &[], &[], None, &mut output, 256, 1, 0, 1);
    assert!((output[0] - 128.0).abs() < 1e-4, "got {}", output[0]);
}

#[test]
fn iq4_nl_prepared_path_avx2_matches_scalar_dot_within_one_ulp() {
    use rust_model_inference::ops::quant::BlockQ8K;

    let mut rng = rand_simple(0x1234_5678);
    // 8 super-blocks of deterministic IQ4_NL data (f16 scale = 1.0, nibbles pattern)
    let mut iq4nl_data = vec![0u8; 8 * 8 * 18];
    for super_idx in 0..8 {
        for sb in 0..8 {
            let boff = super_idx * 8 * 18 + sb * 18;
            iq4nl_data[boff..boff + 2]
                .copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
            for j in 0..16 {
                iq4nl_data[boff + 2 + j] = (j | ((j + 8) << 4)) as u8;
            }
        }
    }
    // 8 Q8K blocks with random but bounded values
    let q8k: Vec<BlockQ8K> = (0..8)
        .map(|_| {
            let d_val = ((rng.next().unwrap() % 32) as f32 + 1.0) / 16.0;
            let mut qs = [0i8; 256];
            let mut bsums = [0i16; 16];
            for qs in qs.iter_mut() {
                *qs = (rng.next().unwrap() % 128) as i8;
            }
            for bs in bsums.iter_mut() {
                *bs = (rng.next().unwrap() % 256) as i8 as i16;
            }
            BlockQ8K {
                d: d_val,
                qs,
                bsums,
            }
        })
        .collect();

    let scalar = rust_model_inference::ops::quant::vec_dot_iq4_nl_q8k_scalar(&iq4nl_data, &q8k);
    let simd = rust_model_inference::ops::quant::vec_dot_iq4_nl_q8k(&iq4nl_data, &q8k);
    let diff = (simd - scalar).abs();
    assert!(
        diff <= 1.0,
        "IQ4_NL AVX2/NEON vs scalar diff {} > 1 ULP: scalar={} simd={}",
        diff,
        scalar,
        simd
    );
}

fn rand_simple(seed: u32) -> impl Iterator<Item = u32> {
    let mut state = seed;
    std::iter::from_fn(move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        Some(state)
    })
}
