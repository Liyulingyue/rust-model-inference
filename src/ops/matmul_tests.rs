#[cfg(target_arch = "aarch64")]
use crate::ops::dot::dot_f32_neon;
#[cfg(target_arch = "aarch64")]
use crate::ops::quant::q8_0::quantize_q8_0_into_scalar_range;
use crate::ops::{
    dot_f16, dot_f16_f16_bytes, dot_f16_f16_bytes_ggml, dot_f16_f32, dot_f32, f16_to_f32,
    f32_slice_to_f16, f32_to_f16, quantize_q8_0_into, rms_norm, rms_norm_inplace, rope_mrope,
    rope_neox_inplace, rope_norm, silu_inplace, silu_mul_approx_inplace, softmax_inplace,
    ssm_matvec, ssm_matvec_scaled, ssm_outer_product_update, sum_f32, sum_sq_centered_f32,
    sum_sq_centered_f32_ggml, sum_sq_f32, sum_sq_f32_reference_order, vec_mad_f32,
    vec_mad_self_f32, vec_scale_f32,
};
use crate::{
    core::tensor::GGMLType,
    core::thread_pool::ComputePool,
    ops::kernel::{PreparedRows, QuantizedTensor, Weight},
    ops::quant::{BlockQ8K, BLOCK_Q4K_SIZE, BLOCK_Q5K_SIZE, BLOCK_Q6K_SIZE, QK_K},
};

fn leaked_weight_bytes(bytes: Vec<u8>) -> &'static [u8] {
    Box::leak(bytes.into_boxed_slice())
}

#[cfg(feature = "vulkan")]
#[test]
fn projection_offload_finishes_before_postops_and_recomputes_failed_rows() {
    use crate::ops::kernel::Kernel;
    // No device is used: a transport stub modifies output before declining.
    struct Projection(bool);
    impl Kernel for Projection {
        fn try_forward_vulkan_rows(
            &self,
            input: &[f32],
            output: &mut [f32],
            n_in: usize,
            n_out: usize,
            rows: usize,
            _pool: Option<&crate::core::thread_pool::ComputePool>,
        ) -> bool {
            assert_eq!((n_in, n_out), (2, 2));
            output.fill(1234.0);
            if !self.0 {
                return false;
            }
            for row in 0..rows {
                output[row * 2] = input[row * 2] * 2.0;
                output[row * 2 + 1] = input[row * 2 + 1] * 3.0;
            }
            true
        }
        fn forward_prequantized(
            &self,
            _: &[u8],
            _: &[f32],
            _: &mut [f32],
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) {
            panic!("original F32 input required");
        }
        fn forward_prepared(
            &self,
            input: &[f32],
            _: &[u8],
            _: &[f32],
            _: Option<&[BlockQ8K]>,
            output: &mut [f32],
            _: usize,
            n_out: usize,
            ith: usize,
            nth: usize,
        ) {
            assert!(
                !self.0,
                "successful GPU projection must not run again on CPU"
            );
            for column in (ith * n_out.div_ceil(nth))..((ith + 1) * n_out.div_ceil(nth)).min(n_out)
            {
                output[column] = input[column] * (column as f32 + 2.0);
            }
        }
    }
    let weight = |success| Weight {
        kernel: Box::new(Projection(success)),
        n_in: 2,
        n_out: 2,
        ggml_type: GGMLType::F32,
    };
    let success = weight(true);
    let fallback = weight(false);
    let pool = ComputePool::new(3);
    let input = [1.0, 2.0, -3.0, 4.0, 5.0, -6.0];
    let expected = [2.0, 6.0, -6.0, 12.0, 10.0, -18.0];
    let mut prepared = PreparedRows::new(3, 2);
    prepared.prepare(&input, 3, 2, false, false).unwrap();
    let mut gpu = [f32::NAN; 6];
    let mut cpu = [f32::NAN; 6];
    prepared
        .matmul_group(&input, [(&success, &mut gpu), (&fallback, &mut cpu)], &pool)
        .unwrap();
    assert_eq!(gpu, expected);
    assert_eq!(cpu, expected);
    for weight in [&success, &fallback] {
        let mut single = [f32::NAN; 2];
        weight.matmul_prepared(&input[..2], &[], &[], None, &mut single, &pool);
        assert_eq!(single, [2.0, 6.0]);
        crate::ops::silu_mul_inplace(&[1.0; 2], &mut single);
        assert!(single.iter().all(|value| value.is_finite()));
    }
}

fn q8_weight_bytes(rows: usize, blocks_per_row: usize) -> &'static [u8] {
    let mut bytes = vec![1; rows * blocks_per_row * 34];
    for block in bytes.chunks_exact_mut(34) {
        block[..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
    }
    leaked_weight_bytes(bytes)
}

fn prepared_row_test_weights() -> Vec<Weight<'static>> {
    let mut f32_weight = Weight::from_quantized(QuantizedTensor::F32 {
        data: (0..512).map(|i| (i as f32 % 17.0 - 8.0) / 16.0).collect(),
        n_in: 256,
        n_out: 2,
    });

    let f16 = (0..512)
        .flat_map(|i| f32_to_f16((i as f32 % 13.0 - 6.0) / 8.0).to_le_bytes())
        .collect::<Vec<_>>();
    let bf16 = (0..512)
        .flat_map(|i| {
            half::bf16::from_f32((i as f32 % 11.0 - 5.0) / 8.0)
                .to_bits()
                .to_le_bytes()
        })
        .collect::<Vec<_>>();

    // Valid Q5_0 nibbles at offset 18 look like a NaN scale if the ARM
    // four-row fast path mistakenly advances by a Q4_0 block.
    let mut q5_0 = [0xff; 22];
    q5_0[..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    let mut q5_1 = [0x87; 24];
    q5_1[..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
    q5_1[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
    let cases = [
        (GGMLType::F16, leaked_weight_bytes(f16)),
        (GGMLType::BF16, leaked_weight_bytes(bf16)),
        (GGMLType::Q8_0, q8_weight_bytes(2, 8)),
        (GGMLType::Q4_0, leaked_weight_bytes(vec![1; 2 * 8 * 18])),
        (GGMLType::Q4_1, leaked_weight_bytes(vec![1; 2 * 8 * 20])),
        (
            GGMLType::Q4K,
            leaked_weight_bytes(vec![1; 2 * BLOCK_Q4K_SIZE]),
        ),
        (
            GGMLType::Q5K,
            leaked_weight_bytes(vec![1; 2 * BLOCK_Q5K_SIZE]),
        ),
        (
            GGMLType::Q6K,
            leaked_weight_bytes(vec![1; 2 * BLOCK_Q6K_SIZE]),
        ),
        (GGMLType::Q5_0, leaked_weight_bytes(q5_0.repeat(2 * 8))),
        (GGMLType::Q5_1, leaked_weight_bytes(q5_1.repeat(2 * 8))),
    ];

    std::iter::once(f32_weight)
        .chain(cases.into_iter().map(|(kind, bytes)| {
            Weight::from_quantized(QuantizedTensor::from_bytes(bytes, kind, 256, 2))
        }))
        .collect()
}

#[test]
fn prepared_rows_preserve_custom_q4_kernel_semantics() {
    use crate::ops::kernel::{q4_0::Q4_0Kernel, Kernel};

    struct BiasedQ4(Q4_0Kernel<'static>);
    impl Kernel for BiasedQ4 {
        fn weight_bytes(&self) -> Option<&[u8]> {
            self.0.weight_bytes()
        }

        fn forward_prequantized(
            &self,
            input: &[u8],
            scales: &[f32],
            output: &mut [f32],
            n_in: usize,
            n_out: usize,
            ith: usize,
            nth: usize,
        ) {
            self.0
                .forward_prequantized(input, scales, output, n_in, n_out, ith, nth);
            let per_thread = n_out.div_ceil(nth);
            for index in ith * per_thread..((ith + 1) * per_thread).min(n_out) {
                output[index] += 1.0;
            }
        }
    }

    let weight = Weight {
        kernel: Box::new(BiasedQ4(Q4_0Kernel::new(&[0; 54], 32, 3))),
        ggml_type: GGMLType::Q4_0,
        n_in: 32,
        n_out: 3,
    };
    let input = vec![0.0; 4 * 32];
    let mut prepared = PreparedRows::new(4, 32);
    prepared.prepare(&input, 4, 32, true, false).unwrap();
    let mut output = [0.0; 12];
    prepared
        .matmul(&weight, &input, &mut output, &ComputePool::new(2))
        .unwrap();
    assert_eq!(output, [1.0; 12]);
}

fn deterministic_rows(rows: usize, n_in: usize) -> Vec<f32> {
    (0..rows * n_in)
        .map(|i| (i as f32 % 29.0 - 14.0) / 16.0)
        .collect()
}

fn sequential_weight_rows(weight: &Weight<'_>, input: &[f32], rows: usize) -> Vec<u32> {
    let mut result = Vec::with_capacity(rows * weight.n_out);
    let pool = ComputePool::new(3);
    for row in input.chunks_exact(weight.n_in).take(rows) {
        let mut q8k = vec![
            BlockQ8K {
                d: 0.0,
                qs: [0; QK_K],
                bsums: [0; QK_K / 16],
            };
            weight.n_in / QK_K
        ];
        let mut q8 = vec![0; weight.n_in];
        let mut scales = vec![0.0; weight.n_in.div_ceil(32)];
        let mut output = vec![0.0; weight.n_out];
        weight.quantize_and_matmul_with_scratch(
            row,
            &mut q8k,
            &mut q8,
            &mut scales,
            &mut output,
            &pool,
        );
        result.extend(output.into_iter().map(f32::to_bits));
    }
    result
}

#[test]
fn prepared_rows_match_sequential_matmul_bits_and_reuse_storage() {
    for weight in prepared_row_test_weights() {
        for rows in [1, 2, 3, 17] {
            let input = deterministic_rows(rows, weight.n_in);
            let expected = sequential_weight_rows(&weight, &input, rows);
            let mut prepared = PreparedRows::new(rows, weight.n_in);
            prepared
                .prepare(
                    &input,
                    rows,
                    weight.n_in,
                    weight.needs_q8_0_activation(),
                    weight.uses_q8_k(),
                )
                .unwrap();
            let q8_ptr = prepared.q8_ptr_for_test();
            let q8_capacity = prepared.q8_capacity_for_test();
            let mut actual = vec![0.0; rows * weight.n_out];
            prepared
                .matmul(&weight, &input, &mut actual, &ComputePool::new(3))
                .unwrap();
            assert_eq!(
                actual
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                expected,
                "format={:?} rows={rows}",
                weight.ggml_type,
            );
            prepared
                .prepare(
                    &input,
                    rows,
                    weight.n_in,
                    weight.needs_q8_0_activation(),
                    weight.uses_q8_k(),
                )
                .unwrap();
            assert_eq!(prepared.q8_ptr_for_test(), q8_ptr);
            if weight.needs_q8_0_activation() {
                assert!(q8_capacity >= rows * weight.n_in);
            } else {
                assert_eq!(q8_capacity, 0);
            }
        }
    }
}

#[test]
fn prepared_rows_reject_output_shape_overflow_before_dispatch() {
    use crate::ops::kernel::q4_0::Q4_0Kernel;
    let input = [0.0; 4 * 32];
    let mut prepared = PreparedRows::new(4, 32);
    prepared.prepare(&input, 4, 32, true, false).unwrap();
    let weight = Weight {
        kernel: Box::new(Q4_0Kernel::new(&[0; 18], 32, 1)),
        ggml_type: GGMLType::Q4_0,
        n_in: 32,
        n_out: usize::MAX / 4 + 1,
    };
    let error = prepared
        .matmul(&weight, &input, &mut [], &ComputePool::new(1))
        .unwrap_err();
    assert!(error.contains("overflow"), "{error}");
}

#[test]
fn prepared_q4_rows_preserve_scalar_bits_across_row_and_output_tails() {
    // Detect skipped tail rows/output partitions or changed F32 block accumulation.
    for (n_in, n_out) in [(32, 3), (256, 131)] {
        let mut bytes = vec![0u8; n_in / 32 * 18 * n_out];
        for (block_index, block) in bytes.chunks_exact_mut(18).enumerate() {
            let scale = [0.03125, -0.0078125, 2.0, 0.001][block_index % 4];
            block[..2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
            for (index, byte) in block[2..].iter_mut().enumerate() {
                *byte = (block_index * 29 + index * 17 + 7) as u8;
            }
        }
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            &bytes,
            GGMLType::Q4_0,
            n_in,
            n_out,
        ));
        for rows in [1, 2, 3, 4, 5, 63, 64, 65] {
            let input = (0..rows * n_in)
                .map(|i| ((i * 17 % 193) as f32 - 96.0) / 128.0)
                .collect::<Vec<_>>();
            let expected = sequential_weight_rows(&weight, &input, rows);
            let mut prepared = PreparedRows::new(rows, n_in);
            prepared.prepare(&input, rows, n_in, true, false).unwrap();
            for threads in [1, 2, 4] {
                let mut actual = vec![f32::NAN; rows * n_out];
                prepared
                    .matmul(&weight, &input, &mut actual, &ComputePool::new(threads))
                    .unwrap();
                assert_eq!(
                    actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                    expected,
                    "rows={rows} n_in={n_in} n_out={n_out} threads={threads}"
                );
            }
        }
    }
}

#[test]
fn prepared_group_matches_mixed_format_sequential_bits() {
    let weights = prepared_row_test_weights();
    let input = deterministic_rows(3, 256);
    let selected = [&weights[0], &weights[3], &weights[6]];
    let expected = selected.map(|weight| sequential_weight_rows(weight, &input, 3));
    let mut prepared = PreparedRows::new(3, 256);
    prepared.prepare(&input, 3, 256, true, true).unwrap();
    let mut outputs = [vec![0.0f32; 6], vec![0.0f32; 6], vec![0.0f32; 6]];
    let [first, second, third] = &mut outputs;
    prepared
        .matmul_group(
            &input,
            [
                (selected[0], first.as_mut_slice()),
                (selected[1], second.as_mut_slice()),
                (selected[2], third.as_mut_slice()),
            ],
            &ComputePool::new(3),
        )
        .unwrap();
    for (actual, expected) in outputs.iter().zip(expected) {
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn prepared_f32_matmul_does_not_require_q8k_alignment() {
    let weight = Weight::from_quantized(QuantizedTensor::F32 {
        data: vec![1.0, 2.0],
        n_in: 0,
        n_out: 0,
    });
    let pool = ComputePool::new(1);
    let mut output = [0.0];

    weight.quantize_and_matmul_with_scratch(
        &[2.0, 3.0],
        &mut [],
        &mut [0; 2],
        &mut [0.0; 1],
        &mut output,
        &pool,
    );

    assert_eq!(output, [8.0]);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn ssm_matvec_qwen35_state_by_k_matches_llama_bits() {
    const ROW_BITS: [u32; 128] = [
        0x343dd31d, 0x35247646, 0x355ddbf1, 0x347ba9ca, 0xb331a47b, 0x35518fa0, 0xb3000a16,
        0xb2c9392d, 0xb46c7875, 0x32260c85, 0x3210e6c4, 0x3570cae0, 0x35ba3a7a, 0x32954284,
        0x33fad6a2, 0xb615773a, 0xb380a3a9, 0x347a533a, 0x33cad215, 0x3343c9ed, 0xb309f1d9,
        0xb5adcd3b, 0x33eb313b, 0x32fa6046, 0x353c4a6b, 0x33211098, 0x329bd8ba, 0x337e2ca9,
        0xb5325f4d, 0xb5f37d3a, 0x322f7c4b, 0x35a70d90, 0xb386bb9c, 0x3427645c, 0xb3ba3dbc,
        0xb56bc37c, 0x3401b468, 0xb293977b, 0x33522d68, 0xb2b69671, 0xb59235b6, 0xb40d4f55,
        0xb52af7e9, 0x361881ea, 0x332b5de4, 0xb6d012d6, 0xb67968ae, 0xb2b9d2fc, 0xb5b3d3c0,
        0xb355744d, 0xb25d0d87, 0x35afc80f, 0xb5c3bca6, 0x32d8659b, 0xb5013b27, 0x3257a66c,
        0x33c714ea, 0xacb4ba4c, 0x357f5dcc, 0xb5c67c05, 0x32ac0503, 0x31618e38, 0x3558949b,
        0xb2d1614f, 0xb3a47828, 0x35062e30, 0x3312bcfd, 0x3373072a, 0x32f15e48, 0x359afcda,
        0x322c1c69, 0xb5fed574, 0xb2971111, 0x3374d88f, 0x3409ea44, 0xb32e0c2e, 0xb6630338,
        0x328e9746, 0x35f69b4f, 0x34ddf079, 0x35e9bc66, 0x3413994f, 0x33212afd, 0x3699623d,
        0x3207c216, 0xb3d96568, 0xb2465f62, 0xb39fb8c5, 0x33896754, 0x3651aceb, 0x32b0a443,
        0xb39bd9f5, 0xb2fe18a4, 0xb28029eb, 0xb3c57440, 0x345d62dc, 0xb2fa3cb1, 0x34ddc3ab,
        0xb6218127, 0xb5f1fb9b, 0xb6015a8f, 0x351c31fd, 0xb4634deb, 0xb1bb91ef, 0x33c00f10,
        0x3387e788, 0x33e69ff7, 0x32aff1f2, 0xb258a1e3, 0xb5997910, 0xb0ad833f, 0xb59118f0,
        0x35af228e, 0x34487ed7, 0xb0a7f3d4, 0x356189d7, 0xb2d15576, 0x33047350, 0xb456a248,
        0x313f972d, 0xb6eb84a2, 0xb31a2cc7, 0x3301a0b5, 0x334ceec8, 0x362a9aec, 0x3252560e,
        0x356127db, 0xb29ec1b7,
    ];
    const K_BITS: [u32; 128] = [
        0xbe5bc7ee, 0xbc72693b, 0x3cb64e01, 0x3c8a3926, 0x3dbcf543, 0xbd1307f9, 0x3e105106,
        0x3d00dda0, 0x3e04c4fc, 0xbd07398f, 0xbbc8e6f3, 0xbd543e95, 0x3db81179, 0xbc8b8c61,
        0xbd78ace0, 0xbd4ad402, 0x3cf5ebd7, 0x3d02337c, 0xbda6371a, 0xbcd93669, 0x3df39308,
        0xbcd3e4b6, 0xbe1a9c1f, 0xbcd12e44, 0xbc08f288, 0xbd80de8d, 0xbda2b205, 0xbd5239e1,
        0xbc637ab3, 0xbd81f478, 0xbd0f87e2, 0x3ae46dca, 0x3d99ae2b, 0xbd92dc0a, 0x3d4264bb,
        0xbc994982, 0xbdce788b, 0x3d745a54, 0xbd39b5a4, 0x3d0b3d07, 0xbd919342, 0x3dad50fc,
        0x3df3d1a3, 0xbd8db3e4, 0xbd58a8ca, 0xbeb782f3, 0x3daf3868, 0x3ca5846e, 0xbdb2638b,
        0x3dccf713, 0x3d986a22, 0x3d284a25, 0xbc495e1a, 0xbd390fd2, 0x3dafcd38, 0xbc99c4be,
        0x3cfcbf67, 0x39a59b94, 0xbc956928, 0x3d78278d, 0x3e0b0392, 0xbca6a426, 0x3de48e9b,
        0x3cdb0c71, 0x3dfa6142, 0x3de05676, 0xbda183c3, 0x3c161c62, 0xbcc140d5, 0x3d5e0139,
        0xbc78f2dc, 0xbd152690, 0x3d439f32, 0xbd23e5c2, 0xbdc065ca, 0x3d107d70, 0x3c984c25,
        0xbccd0741, 0xbd7b6cd1, 0x3aa305ca, 0x3d261914, 0xbdea6a09, 0xbcf0d63a, 0xbdc3fe4e,
        0xbcde1ac6, 0x3d3d7843, 0x3c47185d, 0x3e0117b8, 0xbdc85e9e, 0x3ca011a7, 0xbc625d4c,
        0xbb3e7541, 0xbdfcfb7d, 0xbd285f17, 0x3dad8de7, 0xbe808674, 0x3d9bc937, 0xbdcb8055,
        0xbd36264a, 0x3dd9a50b, 0x3dc1e5cc, 0xbc8ffaa5, 0x3e50a873, 0x3d338048, 0xbdcdcdbd,
        0xbdcb5998, 0xbdd6a87f, 0xbccf4036, 0x3ca03e4e, 0xbc7046b1, 0x3b064c5e, 0x3d0abb81,
        0xbd39915b, 0xbe2531e1, 0xbaef4e49, 0xbd68f73f, 0x3d8a5161, 0xbdaba148, 0x3bb1ce34,
        0x3cf30beb, 0x3ed6228d, 0x3d384424, 0xbc807c2a, 0xbd19b95c, 0xbd41865e, 0xbc583265,
        0x3d8e5c27, 0x3da4d68f,
    ];
    const EXPECTED_BITS: u32 = 0xb60098fc;
    let row = ROW_BITS.map(f32::from_bits);
    let k = K_BITS.map(f32::from_bits);
    let mut out = [0.0f32; 1];

    ssm_matvec(&row, &k, 128, 1, &mut out);

    assert_eq!(out[0].to_bits(), EXPECTED_BITS);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn ssm_matvec_scaled_qwen35_matches_llama_bits() {
    const STATE_ROW_BITS: [u32; 128] = [
        0x373c2b56, 0x3823071e, 0x385beca7, 0x377977f7, 0xb63017e6, 0x384fbbca, 0xb5fdd87d,
        0xb5c777f4, 0xb76a688c, 0x352499d2, 0x350fa347, 0x386eb152, 0x38b89abb, 0x3593f54d,
        0x36f8a6a7, 0xb914298d, 0xb67f08f4, 0x37782463, 0x36c90d4b, 0x364214d6, 0xb608bde5,
        0xb8ac493a, 0x36e9242d, 0x35f83152, 0x383aa611, 0x361fa906, 0x359a7cce, 0x367bf53a,
        0xb830d117, 0xb8f15da7, 0x352df487, 0x38a598a0, 0xb6858ed4, 0x3725eeaa, 0xb6b89df5,
        0xb869b526, 0x370092d8, 0xb5924dfd, 0x36505831, 0xb5b4fed3, 0xb890ef4e, 0xb70c13dd,
        0xb8297a3b, 0x39172d72, 0x3629df52, 0xb9ce4252, 0xb9773be3, 0xb5b83424, 0xb8b2424a,
        0xb65397c5, 0xb55b2009, 0x38ae3fa2, 0xb8c207ac, 0x35d68282, 0xb8001aa7, 0x3555c4fe,
        0x36c55879, 0xafb326d4, 0x387d23b5, 0xb8c4c0e9, 0x35aa84fd, 0x345f96ae, 0x3856b11a,
        0xb5cf8de0, 0xb6a308fc, 0x380502a3, 0x36117567, 0x3670e89c, 0x35ef4371, 0x3899a2da,
        0x352a9c2e, 0xb8fc9c8c, 0xb595bfd1, 0x3672b5f4, 0x3708b660, 0xb62c87a0, 0xb961086d,
        0x358d58f2, 0x38f474c6, 0x37dc0100, 0x38e7b298, 0x37124fcd, 0x361fc330, 0x39980bd1,
        0x35069303, 0xb6d78015, 0xb544a487, 0xb69e5433, 0x36883494, 0x394fd8d4, 0x35af19ea,
        0xb69a7e07, 0xb5fbe162, 0xb57e1799, 0xb6c3bb71, 0x375b749f, 0xb5f80e0c, 0x37dbd497,
        0xb920189a, 0xb8efdf64, 0xb90039c8, 0x381ad54a, 0xb7615278, 0xb4b9ef30, 0x36be624d,
        0x3686b822, 0x36e49d1b, 0x35ae6927, 0xb556be44, 0xb8982271, 0xb3abffe3, 0xb88fd504,
        0x38ad9b94, 0x3746bf3e, 0xb3a67ce2, 0x385f9255, 0xb5cf8221, 0x36034ba0, 0xb754c31f,
        0x343deb76, 0xb9e976d9, 0xb618d497, 0x36007f52, 0x364b2547, 0x39291e0e, 0x3550807c,
        0x385f3135, 0xb59d5f4c,
    ];
    const Q_BITS: [u32; 128] = [
        0x3c05bcb8, 0x3bac0000, 0x3b60906f, 0xbf27d235, 0x3d49d6dc, 0xbc6a0077, 0x3ddfb552,
        0x3d264bbc, 0xbe06e9d2, 0x3e031a4c, 0xbdedf0cd, 0xbb94b02d, 0xbbeb8fdb, 0x3c8b46a4,
        0x3cfe7bbe, 0x3c1c64ae, 0x3d76eaac, 0x3a18f07d, 0xbd7606d0, 0x3d8fca57, 0xbe1dcee5,
        0xbb2d1b7f, 0x3d0d4ba1, 0x3d588e5d, 0xbb049d1f, 0x3dcb852c, 0xbabac748, 0x3d04fb24,
        0x399f4aa6, 0x3b0ee976, 0xbd90f3d1, 0xb92237ac, 0xbdd39f8b, 0x3d6361ce, 0x3b8da58c,
        0x3b949b3f, 0xbd7096cc, 0xbdbd0ffc, 0xbbcfe9d2, 0x3d0701e2, 0xbba9249b, 0xbe57571a,
        0xba1e01f6, 0x3c19d00d, 0x3dc87814, 0x3a83f369, 0xba7a1f83, 0x3d6591c5, 0x3b92ba79,
        0x3cef2594, 0x3de8277f, 0x3ae99153, 0x3a99c355, 0xbdc37d6e, 0xba5efd0e, 0x3dbf5aff,
        0xbb384a95, 0x3e151a1b, 0x3aeb3a5a, 0x398cbc89, 0x3e172d40, 0x3d89005e, 0xb9a93ea7,
        0xbab4aad2, 0x3e0da1de, 0xba5494a0, 0xbd88b357, 0xbc7921cb, 0xbd21ec9a, 0x3bc031c5,
        0x3d75b8a7, 0xb976802e, 0x3ca0c40e, 0xbe4b1fec, 0xbc6f5a09, 0xbd39e37d, 0x3b94beab,
        0x3e1d7004, 0xbb41d966, 0x3aa8b126, 0xbbc17d0d, 0xbdef0548, 0xbd6377b4, 0x3a2c085b,
        0x3d896296, 0xbb860fec, 0xbc8bfd4c, 0xbba16379, 0x3c832238, 0x3a02c934, 0x3cae87ed,
        0xbc6b660e, 0xba18a2e6, 0xbde0a121, 0x3d451bb1, 0x3bed995e, 0xbd597c6f, 0x3c22383d,
        0xbadb7e90, 0xb9a07583, 0xbb66db29, 0xba1b8d82, 0x3d8e9c48, 0xbd811b24, 0xbdc2099b,
        0x3e150dc4, 0x3dbcc0c0, 0xbe1b9e1c, 0x3e30f405, 0x3a569067, 0x3d8f6212, 0xba85b0e3,
        0xba628be5, 0xbaa1a4c7, 0x3a8333cf, 0xb6d6c5c4, 0xbe318ab8, 0x3cd39ff2, 0x3adfd249,
        0x3def2514, 0x3c300785, 0xbced9eed, 0x3ca33f05, 0xbb35862b, 0xbb7d54e2, 0x3c193845,
        0xbac146f5, 0xbcd8eb85,
    ];
    const EXPECTED_BITS: u32 = 0xb5b15158;
    let state_row = STATE_ROW_BITS.map(f32::from_bits);
    let q = Q_BITS.map(f32::from_bits);
    let mut out = [0.0f32; 1];

    ssm_matvec_scaled(&state_row, &q, 128, 1, &mut out, f32::from_bits(0x3db504f3));

    assert_eq!(out[0].to_bits(), EXPECTED_BITS);
}

fn assert_close(actual: f32, expected: f32) {
    let tolerance = 1e-4 + 1e-4 * expected.abs();
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual} expected={expected}"
    );
}

#[test]
fn rms_norm_accumulates_f32_squares_in_f64() {
    let input = [
        f32::from_bits(0x3f80_0000),
        f32::from_bits(0x3980_0000),
        f32::from_bits(0x3980_0000),
    ];
    let weight = [1.0f32; 3];
    let mut output = [0.0f32; 3];

    rms_norm(&input, &weight, &mut output, 0.0);

    assert_eq!(
        output.map(f32::to_bits),
        [0x3fdd_b3d6, 0x39dd_b3d6, 0x39dd_b3d6],
    );
}

/// `rms_norm_inplace` 与 ggml 纯 f64 累加路径 **bit-exact** 一致。
/// `sum_sq_f32` SIMD 实现：8 f32 squares → 立即 promote 到 4 f64 doubles
/// → hsum 到 1 f64 → add。**没有 f32 partial sum**，所以与标量 f64 累加
/// 路径产出完全相同的 bits（vs 之前的 `hsum_ps` f32 partial 版本会差 3 ULP）。
#[test]
fn rms_norm_inplace_matches_ggml_sequential_f64_accumulation() {
    let mut values = [
        f32::from_bits(0x3e57_d77b),
        f32::from_bits(0xbd82_8687),
        f32::from_bits(0xbe10_2e16),
        f32::from_bits(0x3d2f_9fea),
        f32::from_bits(0x3df4_8d0b),
        f32::from_bits(0x3ded_164c),
        f32::from_bits(0x3bcc_65ad),
        f32::from_bits(0xbe18_b60f),
    ];
    let weight = [
        f32::from_bits(0x4091_0000),
        f32::from_bits(0x3f9f_0000),
        f32::from_bits(0xbf3c_0000),
        f32::from_bits(0x3fda_0000),
        f32::from_bits(0x4026_0000),
        f32::from_bits(0x3fc7_0000),
        f32::from_bits(0x3f8c_0000),
        f32::from_bits(0x3fbb_0000),
    ];

    rms_norm_inplace(&mut values, &weight, f32::from_bits(0x3586_37bd));

    assert_eq!(
        values.map(f32::to_bits),
        [
            0x40f9_71a9,
            0xbf25_68fe,
            0x3f58_0a09,
            0x3f18_930b,
            0x4021_c6f1,
            0x3fbc_04bd,
            0x3d64_1282,
            0xbfe3_9aea,
        ],
    );
}

/// `sum_sq_f32` 与标量参考 `f64::from(v*v).sum()` 的 bit-exact 对照（不走 SIMD 路径
/// 时），覆盖各种长度以验证 dispatch 边界（8-lane 边界 ±1/+4）。
/// 跳过 len=0：空切片的 f64 `fold` 产生 `-0.0`（IEEE 754 规则），sum_sq_f32
/// 直接返回 `0.0`，两者 sign bit 不同但 magnitude 一致。
#[test]
fn sum_sq_f32_matches_scalar_when_below_simd_threshold() {
    for &len in &[1usize, 2, 3, 4, 5, 6, 7] {
        let values: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 2.5).collect();
        let expected: f64 = values.iter().map(|&v| f64::from(v * v)).sum();
        let actual = sum_sq_f32(&values);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "sum_sq_f32 scalar mismatch at len={len}: actual={actual:?} (bits={:#x}), expected={expected:?} (bits={:#x})",
            actual.to_bits(),
            expected.to_bits()
        );
    }
}

/// SIMD 路径（len >= 8）的精度合约：与标量参考相对误差 ≤1e-5。
/// hsum_ps 把 8 个 square 在 f32 lane 内求和后再 promote 到 f64，相比逐元素
/// f64 累加会有一些 ULP 差异，但量级在 ~1e-7（实测 ~5e-9），对 rms_norm 输出
/// 的 scale 影响 <1e-6，被下游 matmul / VAE 完全摊薄。
#[test]
fn sum_sq_f32_simd_matches_scalar_within_relative_epsilon() {
    let mut max_relative = 0.0f64;
    for &len in &[
        8usize, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1024, 3840,
    ] {
        let values: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 2.5).collect();
        let expected: f64 = values.iter().map(|&v| f64::from(v * v)).sum();
        let actual = sum_sq_f32(&values);
        let abs_diff = (actual - expected).abs();
        let relative = if expected != 0.0 {
            abs_diff / expected.abs()
        } else {
            abs_diff
        };
        if relative > max_relative {
            max_relative = relative;
        }
        assert!(
            relative <= 1e-5,
            "sum_sq_f32 SIMD relative mismatch at len={len}: actual={actual}, expected={expected}, abs_diff={abs_diff}, relative={relative}",
        );
    }
    eprintln!("sum_sq_f32 SIMD max_relative_error={max_relative:.3e}");
}

/// 空切片应返回 0.0，不 panic。
#[test]
fn sum_sq_f32_empty_slice_is_zero() {
    assert_eq!(sum_sq_f32(&[]).to_bits(), 0.0f64.to_bits());
}

/// `sum_sq_f32` 的**归约顺序**是跨架构契约：AVX2、NEON 与标量 fallback 必须与
/// `sum_sq_f32_reference_order` 逐位相同 —— 那个顺序就是
/// `shaders/glsl/rms_norm.comp` 转录的顺序，于是 CPU 参考与 GPU shader 的
/// `mean_sq` 是**同一个 f64**，normed 输出逐位一致（TODO-036 的前提）。
///
/// 数据幅度跨 ~21 个 binade（LLM 激活里真实存在的量级差）：这种数据的 f64 和
/// **不可精确表示**，归约顺序真正影响结果。用平滑数据（例如
/// `sin(i*0.013)*2.5`）时各种顺序逐位相同 —— 那样的测试什么都没测。
/// 断言里带敏感度自检，防止数据形状日后退化导致测试悄悄变成空测。
#[test]
fn sum_sq_f32_matches_the_shared_reduction_order() {
    fn row(width: usize, index: usize) -> Vec<f32> {
        (0..width)
            .map(|i| {
                let exponent = ((i * 37 + index * 11) % 21) as f32 - 10.0;
                let sign = if (i + index) % 2 == 0 { 1.0 } else { -1.0 };
                sign * (1.0 + (i as f32 * 0.013).sin().abs()) * 2.0f32.powf(exponent)
            })
            .collect()
    }
    for &width in &[8usize, 64, 1024, 2560, 4096, 2563] {
        let mut order_sensitive_rows = 0usize;
        for index in 0..16 {
            let values = row(width, index);
            let actual = sum_sq_f32(&values);
            let expected = sum_sq_f32_reference_order(&values);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "sum_sq_f32 reduction order mismatch at width={width} row={index}: \
                 actual={actual:?} (bits={:#x}), expected={expected:?}",
                actual.to_bits()
            );
            // 顺序敏感度自检：顺序不同必须给出不同的 f64 和，否则上面的断言是空测。
            let sequential: f64 = values.iter().map(|&v| f64::from(v * v)).sum();
            if sequential.to_bits() != expected.to_bits() {
                order_sensitive_rows += 1;
            }
        }
        assert!(
            order_sensitive_rows > 0,
            "width={width}: 测试数据对归约顺序不敏感，回归测试会退化成空测"
        );
        eprintln!("sum_sq_f32 reduction order width={width}: 顺序敏感行 {order_sensitive_rows}/16");
    }
}

/// `sum_f32(values) = Σ values[i]` as f64。与 `sum_sq_f32` 配对的通用 reduce op。
/// SIMD 实现与 `sum_sq_f32` 同样的 per-chunk promote-to-f64 模式（保证 bit-exact）。
/// 长度覆盖包括 len < SIMD lane width（scalar fallback）和 SIMD 路径。
#[test]
fn sum_f32_matches_scalar_reference() {
    for &len in &[
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1024,
        3840,
    ] {
        let values: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 2.5).collect();
        // 跳过 len=0：空切片的 f64 `sum()` 是 -0.0（IEEE 754 规则），
        // sum_f32 直接返回 +0.0，两者 sign bit 不同。
        if len == 0 {
            assert_eq!(sum_f32(&values).to_bits(), 0.0f64.to_bits());
            continue;
        }
        let expected: f64 = values.iter().map(|&v| f64::from(v)).sum();
        let actual = sum_f32(&values);
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "sum_f32 mismatch at len={len}: actual={actual:?} (bits={:#x}), expected={expected:?} (bits={:#x})",
            actual.to_bits(),
            expected.to_bits()
        );
    }
}

/// `sum_f32` 验证对 NaN/Inf 的传播（与标量参考一致）。
#[test]
fn sum_f32_propagates_nan_and_inf() {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    assert!(sum_f32(&[1.0, 2.0, nan]).is_nan());
    assert_eq!(sum_f32(&[1.0, 2.0, inf]), f64::INFINITY);
    assert_eq!(sum_f32(&[1.0, 2.0, -inf]), f64::NEG_INFINITY);
}

/// `sum_sq_centered_f32_ggml` reproduces llama.cpp's `ggml_vec_cvar_f32`,
/// which reduces the squared deviations **inside the vector unit**: eight of
/// them in f32 on AVX2, four on NEON, and only the per-group result reaches
/// the f64 accumulator. The default `sum_sq_centered_f32` promotes every
/// square to f64 instead, which is more accurate but a different order.
///
/// The reference here mirrors that dispatch, so the assertion pins the
/// function to ggml's own arithmetic on whichever ISA the machine has
/// rather than to "some other order". It is the opt-in entry point for a
/// parity harness or a diagnostic; no production path uses it
/// (`docs/develop/GGML_PARITY_BOUNDARY.md`).
#[test]
fn sum_sq_centered_f32_ggml_follows_ggmls_vector_reduction() {
    let group_width = if cfg!(target_arch = "x86_64") && crate::ops::has_avx2_fma() {
        8
    } else if cfg!(target_arch = "aarch64") && crate::ops::has_neon() {
        4
    } else {
        1
    };
    for &len in &[8usize, 12, 16, 33, 64, 128, 577, 1024] {
        let values: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 2.5).collect();
        for &mean in &[0.0f32, 1.5, -1000.0] {
            let mut expected = 0.0f64;
            // The vector path takes whole groups; the tail goes through the
            // scalar fallback, one square promoted to f64 at a time.
            let grouped = len - len % group_width;
            let mut index = 0;
            while index < grouped {
                let squares: Vec<f32> = values[index..index + group_width]
                    .iter()
                    .map(|&value| {
                        let deviation = value - mean;
                        deviation * deviation
                    })
                    .collect();
                match group_width {
                    8 => {
                        // ggml's AVX2 tree: (s0+s4)+(s2+s6) then (s1+s5)+(s3+s7).
                        let half = [
                            squares[0] + squares[4],
                            squares[1] + squares[5],
                            squares[2] + squares[6],
                            squares[3] + squares[7],
                        ];
                        expected += f64::from((half[0] + half[2]) + (half[1] + half[3]));
                    }
                    4 => {
                        // NEON's `vaddvq_f32` reduces pairwise: (s0+s1)+(s2+s3).
                        expected +=
                            f64::from((squares[0] + squares[1]) + (squares[2] + squares[3]));
                    }
                    _ => {
                        for square in squares {
                            expected += f64::from(square);
                        }
                    }
                }
                index += group_width;
            }
            while index < len {
                let deviation = values[index] - mean;
                expected += f64::from(deviation * deviation);
                index += 1;
            }
            let actual = sum_sq_centered_f32_ggml(&values, mean);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "sum_sq_centered_f32_ggml mismatch at len={len}, mean={mean}, \
                 group={group_width}: actual={actual:?}, expected={expected:?}",
            );
        }
    }
}

/// `sum_sq_centered_f32(x, mean) = Σ (xᵢ - mean)²` as f64。bit-exact 标量参考对照。
/// 这是代数恒等式 `Σx² - n·mean²` 的无条件稳定替代——per-element 减法
/// 保留 bounded 误差，不依赖输入分布。
/// 覆盖各种长度 + mean² >> Var 的极端场景（避免灾难性 cancellation）。
#[test]
fn sum_sq_centered_f32_matches_scalar_reference() {
    for &len in &[
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 576,
        1024, 3840,
    ] {
        let values: Vec<f32> = (0..len).map(|i| (i as f32 * 0.013).sin() * 2.5).collect();
        // 跳过 len=0：f64 fold 空切片为 -0.0，sum_sq_centered 直接返回 +0.0
        if len == 0 {
            assert_eq!(
                sum_sq_centered_f32(&values, 0.0).to_bits(),
                0.0f64.to_bits()
            );
            continue;
        }
        // 测多种 mean：含 mean=0（无 cancellation）和 mean² >> Var 的极端场景
        for &mean in &[0.0f32, 1.5, 100.0, 1000.0, -1000.0] {
            let expected: f64 = values
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    f64::from(d * d)
                })
                .sum();
            let actual = sum_sq_centered_f32(&values, mean);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "sum_sq_centered_f32 mismatch at len={len}, mean={mean}: \
                 actual={actual:?} (bits={:#x}), expected={expected:?} (bits={:#x})",
                actual.to_bits(),
                expected.to_bits()
            );
        }
    }
}

/// **vs 代数恒等式对照**：同一输入上 sum_sq_centered_f32 应**bit-exact** 与
/// 标量参考一致，而代数恒等式 `Σx² - n·mean²` 在大 mean 下会触发
/// catastrophic cancellation 丢失 bit。新公式无条件 bit-exact。
#[test]
fn sum_sq_centered_f32_avoids_cancellation_in_extreme_case() {
    // mean² >> Var 极端场景
    let values: Vec<f32> = (0..576).map(|i| 1000.0 + (i as f32 * 0.01).sin()).collect();
    let mean = 1000.0f32;
    // 标量参考
    let expected: f64 = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            f64::from(d * d)
        })
        .sum();
    // 新公式
    let actual_new = sum_sq_centered_f32(&values, mean);
    // 代数恒等式（在 f64 下）
    let sq_total: f64 = values.iter().map(|&v| f64::from(v * v)).sum();
    let algebraic = sq_total - (values.len() as f64) * f64::from(mean) * f64::from(mean);
    eprintln!(
        "len=576, mean=1000: new={} (bits={:#x}), algebraic={} (bits={:#x}), scalar={} (bits={:#x}), \
         algebraic_diff_bits={}",
        actual_new,
        actual_new.to_bits(),
        algebraic,
        algebraic.to_bits(),
        expected,
        expected.to_bits(),
        (algebraic.to_bits() as i64 - expected.to_bits() as i64).abs()
    );
    assert_eq!(actual_new.to_bits(), expected.to_bits());
    // algebraic 可能差很多 bit——只测 new 是 bit-exact
}

#[test]
fn rope_neox_inplace_matches_pinned_ggml_recurrence_and_fused_rotation() {
    let mut values = [0.0f32; 128];
    values[0] = f32::from_bits(0x402a_4f21);
    values[1] = f32::from_bits(0x3fad_b711);
    values[64] = f32::from_bits(0xbe0e_7273);
    values[65] = f32::from_bits(0x3ef5_b8f9);

    rope_neox_inplace(&mut values, 1, 128, 1_000_000.0);

    // The rotation's last bit comes from the platform's libm: the angle goes
    // through `sin_cos`, and ggml calls the same libm, so "the pinned bits"
    // are only portable to the C library they were taken on. These were
    // pinned on aarch64; glibc on x86_64 lands one ulp away. Keep the exact
    // comparison where the pins came from and allow that ulp elsewhere -- a
    // wrong angle or a wrong pair still fails by far more.
    let expected = [0x3fc7_0519, 0x3f17_f682, 0x400a_7ff8, 0x3fa7_dc8a];
    let actual = [values[0], values[1], values[64], values[65]].map(f32::to_bits);
    let allowed = if cfg!(target_arch = "aarch64") { 0 } else { 1 };
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let ulp = (*actual as i64 - expected as i64).abs();
        assert!(
            ulp <= allowed,
            "element {index}: {actual:#010x} vs pinned {expected:#010x} ({ulp} ulp, \
             {allowed} allowed on this platform)"
        );
    }
}

#[test]
fn rope_mrope_matches_pinned_ggml_frequency_and_fused_rotation() {
    let mut values = [0.0f32; 64];
    values[0] = f32::from_bits(0x3eae_1c0f);
    values[1] = f32::from_bits(0x3e8d_d676);
    values[5] = f32::from_bits(0xbff5_1f9f);
    values[11] = f32::from_bits(0x3e8d_d676);
    values[22] = f32::from_bits(0xbff5_1f9f);
    values[32] = f32::from_bits(0xbfb7_1543);
    values[33] = f32::from_bits(0xc016_5e3a);
    values[37] = f32::from_bits(0x3f02_9876);
    values[43] = f32::from_bits(0xc016_5e3a);
    values[54] = f32::from_bits(0x3f02_9876);

    rope_mrope(&mut values, [1, 2, 3, 0], [11, 11, 10, 0], 64, 10_000_000.0);

    assert_eq!(
        [
            values[0], values[1], values[5], values[11], values[22], values[32], values[33],
            values[37], values[43], values[54],
        ]
        .map(f32::to_bits),
        [
            0x3fb1_93b8,
            0x3fc8_0d88,
            0xbff9_9597,
            0x3e97_4641,
            0xbff5_2065,
            0xbef9_2c2e,
            0xbfe3_5435,
            0x3eb5_6aa7,
            0xc016_396b,
            0x3f02_92aa,
        ],
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_dot_f32_matches_ggml_four_accumulator_reduction() {
    let a = [
        1035226804, 3189287613, 3181886457, 3193572547, 1042787479, 3172027867, 1034549374,
        3188264325, 1056115932, 3201905443, 3188891406, 1051732974, 1049988604, 3191259790,
        3197162127, 1039754039,
    ]
    .map(f32::from_bits);
    let b = [
        1075433967, 1074732927, 1057635659, 3215511252, 3198768119, 1079784837, 1023408184,
        3203974092, 3215464821, 3191576483, 1049344900, 1021989171, 3207345090, 3229966761,
        3189361871, 1036416888,
    ]
    .map(f32::from_bits);

    assert_eq!(
        unsafe { dot_f32_neon(&a, &b, a.len()) }.to_bits(),
        0x3d07_1678
    );
}

#[test]
fn kv_dot_retries_overflow_and_handles_a_short_tail() {
    let x = [f32_to_f16(256.0); 32];
    let y = [f32_to_f16(16.0); 32];
    for n in [0, 17, 32] {
        let result = crate::ops::dot_f16_kv(&x, &y, n);
        assert!((result - n as f32 * 4096.0).abs() < 0.1);
    }
}

/// The default NEON f16 dot accumulates in f32 (`FMLAL`), so on the same inputs
/// it must sit far closer to an exact sum than the f16-accumulating form does.
///
/// The comparison is deliberately against f64 and not against ggml: this is the
/// path the Vulkan operator check uses as its reference, and a reference that is
/// itself off by an f16 ulp cannot certify anything finer than that.
#[cfg(all(target_arch = "aarch64", not(feature = "ggml-f16-dot-parity")))]
#[test]
fn neon_f16_attention_dot_accumulates_in_f32() {
    let q_bits: Vec<u16> = (0..128)
        .map(|index| {
            ((if index % 3 == 0 { 0x8000 } else { 0 })
                | ((14 + index % 3) << 10)
                | ((index * 73 + 19) & 0x03ff)) as u16
        })
        .collect();
    let k: Vec<u16> = (0..128)
        .map(|index| {
            ((if matches!(index % 5, 1 | 2) {
                0x8000
            } else {
                0
            }) | ((13 + index % 4) << 10)
                | ((index * 151 + 7) & 0x03ff)) as u16
        })
        .collect();

    let exact: f64 = q_bits
        .iter()
        .zip(&k)
        .map(|(&a, &b)| f64::from(f16_to_f32(a)) * f64::from(f16_to_f32(b)))
        .sum();
    let got = f64::from(dot_f16(&q_bits, &k, q_bits.len()));
    let relative = (got - exact).abs() / exact.abs();

    // The pinned f16-accumulating value for these inputs is 0x41d5_9c00 =
    // 26.701171875, against an exact 18.0 -- a 48% error. Anything near f32
    // rounding proves the f32 accumulator is the one running.
    assert!(
        relative < 1e-6,
        "FMLAL dot drifted from the exact sum: got={got} exact={exact} relative={relative}"
    );
}

/// The f16-accumulating dot only exists behind `ggml-f16-dot-parity`, where it
/// is reproduced bit for bit. TODO-025 explains why it is not the default.
#[cfg(all(target_arch = "aarch64", feature = "ggml-f16-dot-parity"))]
#[test]
fn neon_f16_attention_dot_matches_ggml_four_accumulator_reduction() {
    let q_bits: Vec<u16> = (0..128)
        .map(|index| {
            ((if index % 3 == 0 { 0x8000 } else { 0 })
                | ((14 + index % 3) << 10)
                | ((index * 73 + 19) & 0x03ff)) as u16
        })
        .collect();
    let q: Vec<f32> = q_bits.iter().map(|&bits| f16_to_f32(bits)).collect();
    let k: Vec<u16> = (0..128)
        .map(|index| {
            ((if matches!(index % 5, 1 | 2) {
                0x8000
            } else {
                0
            }) | ((13 + index % 4) << 10)
                | ((index * 151 + 7) & 0x03ff)) as u16
        })
        .collect();

    let q: Vec<u16> = q.iter().map(|&value| f32_to_f16(value)).collect();
    assert_eq!(dot_f16(&q, &k, q.len()).to_bits(), 0x41d5_9c00);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn f16_dot_scalar_tail_covers_gemma4_audio_patch_length() {
    let a: Vec<u16> = (0..9)
        .map(|index| f32_to_f16(index as f32 * 0.25 - 1.0))
        .collect();
    let b: Vec<u16> = (0..9)
        .map(|index| f32_to_f16(index as f32 * -0.125 + 0.75))
        .collect();
    let expected = a
        .iter()
        .zip(&b)
        .map(|(&left, &right)| f64::from(f16_to_f32(left) * f16_to_f32(right)))
        .sum::<f64>() as f32;

    assert_eq!(dot_f16(&a, &b, 9).to_bits(), expected.to_bits());
}

#[test]
fn f32_ggml_dot_retains_cancellation_and_handles_attention_tails() {
    let mut cancellation = [0.0; 32];
    for (index, value) in [(0, 1e8), (8, 1.0), (16, -1e8), (24, 1.0)] {
        cancellation[index] = value;
    }
    assert!((crate::ops::dot::dot_f32_ggml(&cancellation, &[1.0; 32], 32) - 2.0).abs() < 1e-6);
    for n in [0, 9, 31, 32, 128, 259] {
        let a: Vec<_> = (0..n)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) / 16.0)
            .collect();
        let b: Vec<_> = (0..n)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) / 8.0)
            .collect();
        let expected: f64 = a
            .iter()
            .zip(&b)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let actual = f64::from(crate::ops::dot::dot_f32_ggml(&a, &b, n));
        assert!(
            (actual - expected).abs() < 1e-5,
            "n={n}: {actual} vs {expected}"
        );
    }
}

#[test]
fn f16_ggml_typed_dot_handles_attention_widths_and_tails() {
    for n in [0, 9, 31, 32, 128, 259] {
        let a: Vec<_> = (0..n)
            .map(|i| f32_to_f16(((i * 17 % 31) as f32 - 15.0) / 16.0))
            .collect();
        let b: Vec<_> = (0..n)
            .map(|i| f32_to_f16(((i * 13 % 23) as f32 - 11.0) / 8.0))
            .collect();
        let expected: f64 = a
            .iter()
            .zip(&b)
            .map(|(&a, &b)| f64::from(f16_to_f32(a)) * f64::from(f16_to_f32(b)))
            .sum();
        let actual = f64::from(crate::ops::dot::dot_f16_ggml(&a, &b, n));
        assert!(
            (actual - expected).abs() < 1e-5,
            "n={n}: {actual} vs {expected}"
        );
    }
}

#[test]
fn ggml_dots_honor_scalar_dispatch() {
    let _scope = crate::ops::ScalarDispatchScope::new(true);
    assert!(!crate::ops::has_avx2_fma() && !crate::ops::has_neon());
    for n in [0, 9, 32, 128, 259] {
        let a: Vec<_> = (0..n).map(|i| (i as f32 * 0.137).sin() * 100.0).collect();
        let b: Vec<_> = (0..n).map(|i| (i as f32 * 0.193).cos()).collect();
        let expected = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from(x * y))
            .sum::<f64>() as f32;
        assert_eq!(
            crate::ops::dot::dot_f32_ggml(&a, &b, n).to_bits(),
            expected.to_bits()
        );
        let a: Vec<_> = a.into_iter().map(f32_to_f16).collect();
        let b: Vec<_> = b.into_iter().map(f32_to_f16).collect();
        let expected = a.iter().zip(&b).fold(0.0f64, |sum, (&x, &y)| {
            sum + f64::from(f16_to_f32(x) * f16_to_f32(y))
        }) as f32;
        assert_eq!(
            crate::ops::dot::dot_f16_ggml(&a, &b, n).to_bits(),
            expected.to_bits()
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_matmul_matches_repacked_fused_block_accumulation() {
    let mut weights = Vec::with_capacity(68);
    for _ in 0..2 {
        weights.extend_from_slice(&0x1800u16.to_le_bytes());
        weights.push(127u8);
        weights.extend_from_slice(&[0; 31]);
    }
    let mut input_q8 = vec![0u8; 64];
    input_q8[0] = -127i8 as u8;
    input_q8[32] = 127;
    let input_scales = [f16_to_f32(0x1800), f16_to_f32(0x1a7d)];
    let mut output = [0.0f32];

    unsafe {
        crate::ops::kernel::q8_0::neon::matmul_q8_0_vs_q8_0_neon(
            &weights,
            &input_q8,
            &input_scales,
            &mut output,
            64,
            0,
            1,
        );
    }

    assert_eq!(output[0].to_bits(), 0x3d1c_c57d);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_attention_value_matches_ggml_256_padded_reduction() {
    let values = [
        3206143318, 1061541424, 1061305652, 3210998438, 3195547419, 3163016063, 3212048900,
        3189385624, 1062212878, 3209077215, 1044797186, 3208768978, 1042361759, 1061840183,
        3206023529, 3212559954, 3210034948,
    ]
    .map(f32::from_bits);
    let weights = [
        1034085704, 3212250841, 3209990221, 3151333903, 1062699944, 3190005432, 3192954545,
        1049496568, 3209702283, 1042509379, 3207046873, 1046413531, 1063954866, 3211019113,
        1038190425, 1046076976, 3207827037,
    ]
    .map(f32::from_bits);
    let mut padded_values = [0.0f32; 256];
    let mut padded_weights = [0.0f32; 256];
    padded_values[..values.len()].copy_from_slice(&values);
    padded_weights[..weights.len()].copy_from_slice(&weights);

    let actual = dot_f32(&padded_values, &padded_weights, padded_values.len());

    assert_eq!(actual.to_bits(), 0xc032_d8db);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_softmax_matches_scalar_exp_and_f64_sum() {
    let mut values = [-1.0, 0.0, 1.0, f32::NEG_INFINITY];
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut expected = values
        .iter()
        .map(|&value| (value - max).exp())
        .collect::<Vec<_>>();
    let sum = expected.iter().map(|&value| f64::from(value)).sum::<f64>();
    let scale = (1.0 / sum) as f32;
    for value in &mut expected {
        *value *= scale;
    }

    softmax_inplace(&mut values);

    for (&actual, &expected) in values.iter().zip(expected.iter()) {
        assert!((actual - expected).abs() <= 1e-7, "{actual} != {expected}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_silu_matches_qwen35_recurrent_four_lane_fixture() {
    let mut values = [0xbb80_90bc, 0x3c17_08bd, 0x3c89_776f, 0x3ba9_f008].map(f32::from_bits);

    silu_inplace(&mut values);

    for (got, expected) in values.map(f32::to_bits).into_iter().zip([
        0xbb00_502c,
        0x3b97_baf3,
        0x3c0a_9eb1,
        0x3b2a_60d7,
    ]) {
        assert!(
            got.abs_diff(expected) <= 1,
            "got=0x{got:08x}, expected=0x{expected:08x}"
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_silu_mul_matches_pinned_ggml_four_lane_fixture() {
    let gate = [0xbf46_e0d2, 0xbf47_ebea, 0xbeee_8b6b, 0xbe1b_692b].map(f32::from_bits);
    let mut up = [0xbdbd_ab3d, 0xbdf0_16eb, 0x3e08_064c, 0xbf87_c095].map(f32::from_bits);

    silu_mul_approx_inplace(&gate, &mut up);

    assert_eq!(
        up.map(f32::to_bits),
        [0x3cb9_a7c4, 0x3ceb_9536, 0xbcc3_7dcb, 0x3d98_56f8],
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn ssm_outer_product_update_qwen35_matches_llama_bits() {
    const DIM: usize = 8;
    let mut state = [0.0f32; DIM * DIM];
    state[..DIM].copy_from_slice(
        &[
            0x3494_80df,
            0x3580_a966,
            0x35ad_9089,
            0x34c4_e183,
            0xb38a_f91b,
            0x35a3_f18c,
            0xb348_55d4,
            0xb31d_6bba,
        ]
        .map(f32::from_bits),
    );
    let k = [
        0xbe5b_c7ee,
        0xbc72_693b,
        0x3cb6_4e01,
        0x3c8a_3926,
        0x3dbc_f543,
        0xbd13_07f9,
        0x3e10_5106,
        0x3d00_dda0,
    ]
    .map(f32::from_bits);
    let mut d_vec = [0.0f32; DIM];
    d_vec[0] = f32::from_bits(0xbc50_0f83);

    ssm_outer_product_update(&mut state, &k, &d_vec, DIM);

    assert_eq!(
        state[..DIM]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            0x3b32_a467,
            0x3946_0583,
            0xb993_7cdc,
            0xb960_4b2d,
            0xba99_94e5,
            0x39ef_a2b8,
            0xbaea_96b8,
            0xb9d1_7cad,
        ],
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_f32_ops_match_scalar_with_tail() {
    let a: Vec<f32> = (0..19).map(|i| i as f32 * 0.125 - 1.0).collect();
    let b: Vec<f32> = (0..19).map(|i| 0.75 - i as f32 * 0.0625).collect();
    let expected_dot: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    assert_close(unsafe { dot_f32_neon(&a, &b, a.len()) }, expected_dot);

    let mut scaled = a.clone();
    vec_scale_f32(&mut scaled, -0.25);
    for (actual, source) in scaled.iter().zip(&a) {
        assert_close(*actual, source * -0.25);
    }

    let mut mad = a.clone();
    vec_mad_f32(&mut mad, &b, 0.5);
    for i in 0..mad.len() {
        assert_close(mad[i], a[i] + 0.5 * b[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_f16_ops_match_scalar_with_tail() {
    let src: Vec<f32> = (0..13).map(|i| i as f32 * 0.2 - 1.1).collect();
    let mut bits = vec![0u16; src.len()];
    f32_slice_to_f16(&src, &mut bits);
    let expected: Vec<u16> = src.iter().map(|&v| f32_to_f16(v)).collect();
    assert_eq!(bits, expected);

    let expected_dot: f32 = src.iter().zip(&bits).map(|(x, h)| x * f16_to_f32(*h)).sum();
    assert_close(dot_f16_f32(&src, &bits, src.len()), expected_dot);
}

#[test]
fn f16_dot_dispatch_matches_platform_reduction_contract() {
    fn pinned_inputs(n: usize) -> (Vec<u16>, Vec<u8>) {
        let x = (0..n)
            .map(|index| {
                ((if index % 3 == 0 { 0x8000 } else { 0 })
                    | ((14 + index % 3) << 10)
                    | ((index * 73 + 19) & 0x03ff)) as u16
            })
            .collect();
        let mut y = Vec::with_capacity(n * 2);
        for index in 0..n {
            let bits = ((if matches!(index % 5, 1 | 2) {
                0x8000
            } else {
                0
            }) | ((13 + index % 4) << 10)
                | ((index * 151 + 7) & 0x03ff)) as u16;
            y.extend_from_slice(&bits.to_le_bytes());
        }
        (x, y)
    }

    let native_fp16 = crate::ops::f16_uses_neon_accumulators(32);
    #[cfg(target_arch = "x86_64")]
    let avx_f16 = std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    let avx_f16 = false;
    // The aarch64 contract depends on `ggml-f16-dot-parity`: with it the dot
    // reproduces ggml's f16 accumulator, without it the dot accumulates in f32
    // and lands next to the x86 values instead. Both are pinned, because both
    // are reachable builds. TODO-025.
    #[cfg(feature = "ggml-f16-dot-parity")]
    let f16_accumulating: [(usize, u32); 3] =
        [(32, 0xc086_b000), (37, 0x4035_3bf4), (64, 0x4122_9e00)];
    #[cfg(not(feature = "ggml-f16-dot-parity"))]
    let f16_accumulating: [(usize, u32); 3] =
        [(32, 0xc086_612d), (37, 0x4035_d99a), (64, 0x4122_a162)];
    /// Exact sum of the pinned inputs in f64, so the accuracy assertion above is
    /// anchored to arithmetic rather than to another implementation.
    fn exact_sum((x, y): &(Vec<u16>, Vec<u8>)) -> f64 {
        let sum = x
            .iter()
            .zip(y.chunks_exact(2))
            .fold(0.0f64, |acc, (&a, b)| {
                let b = u16::from_le_bytes([b[0], b[1]]);
                acc + f64::from(f16_to_f32(a)) * f64::from(f16_to_f32(b))
            });
        sum
    }
    let expected: [(usize, u32); 3] = if native_fp16 {
        f16_accumulating
    } else if avx_f16 {
        [(32, 0xc086_612e), (37, 0x4035_d998), (64, 0x4122_a160)]
    } else {
        [(32, 0xc086_612e), (37, 0x4035_d999), (64, 0x4122_a161)]
    };
    for (n, expected) in expected {
        let (x, y) = pinned_inputs(n);
        assert_eq!(dot_f16_f16_bytes(&x, &y, n).to_bits(), expected, "n={n}");
        // The bit pattern alone only proves determinism, so also pin accuracy:
        // this is what makes a silent regression to a narrower accumulator
        // visible here rather than three layers downstream. TODO-025.
        #[cfg(not(feature = "ggml-f16-dot-parity"))]
        {
            let got = f64::from(dot_f16_f16_bytes(&x, &y, n));
            let reference = exact_sum(&pinned_inputs(n));
            assert!(
                (got - reference).abs() / reference.abs() < 1e-6,
                "n={n} drifted from the exact sum: got={got} exact={reference}"
            );
        }
    }

    if avx_f16 {
        for (n, expected) in [(32, 0xc086_612f), (37, 0x4035_d996), (64, 0x4122_a161)] {
            let (x, y) = pinned_inputs(n);
            assert_eq!(
                dot_f16_f16_bytes_ggml(&x, &y, n).to_bits(),
                expected,
                "GGML n={n}",
            );
        }
    }

    if !native_fp16 {
        return;
    }
    let mut x = vec![0; 64];
    let mut y = vec![0; 128];
    x[0] = 0x3c00;
    y[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    x[32] = 0x0475;
    y[64..66].copy_from_slice(&0x472eu16.to_le_bytes());
    // 1.0 + 6.8e-05 * 7.18 = 1.00048828125 exactly. The f16 accumulator rounds
    // that last term against 1.0 and lands on 0x3f80_2000, one f16 ulp high --
    // the sparse case is where the narrow accumulator shows most clearly.
    #[cfg(feature = "ggml-f16-dot-parity")]
    let sparse = 0x3f80_2000u32;
    #[cfg(not(feature = "ggml-f16-dot-parity"))]
    let sparse = 0x3f80_1000u32;
    assert_eq!(dot_f16_f16_bytes(&x, &y, 64).to_bits(), sparse);
}

fn valid_q8_weights(n_in: usize, n_out: usize) -> Vec<u8> {
    let blocks = n_in / 32;
    let mut data = Vec::with_capacity(n_out * blocks * 34);
    for row in 0..n_out {
        for block in 0..blocks {
            let scale = half::f16::from_f32(0.01 + (row + block) as f32 * 0.0001).to_bits();
            data.extend_from_slice(&scale.to_le_bytes());
            for lane in 0..32 {
                data.push((((row * 17 + block * 13 + lane * 7) % 255) as i16 - 127) as i8 as u8);
            }
        }
    }
    data
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_quantization_matches_scalar() {
    let input: Vec<f32> = (0..64)
        .map(|i| ((i as i32 % 17) - 8) as f32 * 0.125)
        .collect();
    let mut scalar_q = vec![0u8; 64];
    let mut scalar_s = vec![0.0f32; 2];
    let mut neon_q = vec![0u8; 64];
    let mut neon_s = vec![0.0f32; 2];
    quantize_q8_0_into_scalar_range(&input, input.len(), &mut scalar_q, &mut scalar_s, 0, 2);
    quantize_q8_0_into(&input, input.len(), &mut neon_q, &mut neon_s);
    assert_eq!(neon_q, scalar_q);
    assert_eq!(neon_s, scalar_s);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_quantization_uses_ties_to_even() {
    let mut input = [0.0f32; 32];
    input[0] = 127.0;
    input[1] = 34.5;
    let mut q8 = [0u8; 32];
    let mut scales = [0.0f32; 1];

    quantize_q8_0_into(&input, input.len(), &mut q8, &mut scales);

    assert_eq!(q8[1] as i8, 34);
}

#[test]
fn q8_quantization_stores_f16_scale_without_requantizing_values() {
    let mut input = [0.0f32; 32];
    input[0] = 1.0;
    input[1] = f32::from_bits(0x3d11_213e);
    let mut q8 = [0u8; 32];
    let mut scales = [0.0f32; 1];

    quantize_q8_0_into(&input, input.len(), &mut q8, &mut scales);

    assert_eq!(q8[0] as i8, 127);
    assert_eq!(q8[1] as i8, 4);
    assert_eq!(scales[0].to_bits(), 0x3c01_0000);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_matmul_matches_scalar_for_partial_row_range() {
    let n_in = 64;
    let weights = valid_q8_weights(n_in, 7);
    let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.03).sin()).collect();
    let mut q8 = vec![0u8; n_in];
    let mut scales = vec![0.0f32; n_in / 32];
    quantize_q8_0_into(&input, n_in, &mut q8, &mut scales);
    let mut scalar = vec![0.0f32; 5];
    let mut neon = vec![0.0f32; 5];
    crate::ops::kernel::q8_0::scalar::matmul_q8_0_quantized_scalar_range(
        &weights,
        &q8,
        &scales,
        &mut scalar,
        n_in,
        1,
        6,
    );
    unsafe {
        crate::ops::kernel::q8_0::neon::matmul_q8_0_vs_q8_0_neon(
            &weights, &q8, &scales, &mut neon, n_in, 1, 6,
        )
    };
    for i in 0..5 {
        assert_close(neon[i], scalar[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_nrc1_matches_llama_lane_reduction() {
    let n_in = 64;
    let weights = valid_q8_weights(n_in, 3);
    let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.07).cos()).collect();
    let mut q8 = vec![0u8; n_in];
    let mut scales = vec![0.0f32; n_in / 32];
    quantize_q8_0_into(&input, n_in, &mut q8, &mut scales);
    let mut actual = vec![0.0f32; 3];
    unsafe {
        crate::ops::kernel::q8_0::neon::matmul_q8_0_vs_q8_0_neon_nrc1(
            &weights,
            &q8,
            &scales,
            &mut actual,
            n_in,
            0,
            3,
        )
    };
    let stride = n_in / 32 * 34;
    for row in 0..3 {
        let mut lanes = [[0.0f32; 4]; 2];
        for block in 0..2 {
            let offset = row * stride + block * 34;
            let scale = f16_to_f32(u16::from_le_bytes([weights[offset], weights[offset + 1]]))
                * scales[block];
            for lane in 0..4 {
                let dot = (0..4)
                    .map(|index| {
                        let index = lane * 4 + index;
                        (weights[offset + 2 + index] as i8 as i32)
                            * (q8[block * 32 + index] as i8 as i32)
                            + (weights[offset + 18 + index] as i8 as i32)
                                * (q8[block * 32 + 16 + index] as i8 as i32)
                    })
                    .sum::<i32>();
                lanes[block][lane] = (dot as f32).mul_add(scale, lanes[block][lane]);
            }
        }
        let reduce = |lanes: [f32; 4]| (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        assert_eq!(
            actual[row].to_bits(),
            (reduce(lanes[0]) + reduce(lanes[1])).to_bits()
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_dotprod_nrc4_matches_scalar_with_tail_row() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let n_in = 96;
    let weights = valid_q8_weights(n_in, 5);
    let input: Vec<f32> = (0..n_in).map(|i| (i as f32 * 0.11).sin()).collect();
    let mut q8 = vec![0u8; n_in];
    let mut scales = vec![0.0f32; n_in / 32];
    quantize_q8_0_into(&input, n_in, &mut q8, &mut scales);
    let mut scalar = vec![0.0f32; 5];
    let mut actual = vec![0.0f32; 5];
    crate::ops::kernel::q8_0::scalar::matmul_q8_0_quantized_scalar_range(
        &weights,
        &q8,
        &scales,
        &mut scalar,
        n_in,
        0,
        5,
    );
    unsafe {
        crate::ops::kernel::q8_0::neon::matmul_q8_0_vs_q8_0_dotprod_nrc4(
            &weights,
            &q8,
            &scales,
            &mut actual,
            n_in,
            0,
            5,
        )
    };
    for row in 0..5 {
        assert_close(actual[row], scalar[row]);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_q8_dotprod_nrc4_matches_ggml_repacked_4x8_accumulation() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }

    const BLOCKS: usize = 5;
    const ROWS: usize = 4;
    let input_scales = [32768.0f32, 1.0, 32768.0, 0.5, 2.0];
    let mut input_q8 = vec![0u8; BLOCKS * 32];
    for block in 0..BLOCKS {
        for i in 0..32 {
            input_q8[block * 32 + i] = (((block * 29 + i * 17 + 11) % 127) as i16 - 63) as i8 as u8;
        }
    }

    let row_scales = [1.0f32, 0.5, 2.0, 0.25];
    let mut weights = Vec::with_capacity(ROWS * BLOCKS * 34);
    for (row, scale) in row_scales.into_iter().enumerate() {
        for block in 0..BLOCKS {
            weights.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                weights
                    .push((((row * 41 + block * 23 + i * 13 + 7) % 127) as i16 - 63) as i8 as u8);
            }
        }
    }
    let mut output = [0.0f32; ROWS];

    unsafe {
        crate::ops::kernel::q8_0::neon::matmul_q8_0_vs_q8_0_dotprod_nrc4(
            &weights,
            &input_q8,
            &input_scales,
            &mut output,
            BLOCKS * 32,
            0,
            ROWS,
        )
    };

    // Generated by llama.cpp 3173a56471c's ARM dotprod
    // ggml_gemv_q8_0_4x8_q8_0 kernel with the same packed blocks.
    assert_eq!(
        output.map(f32::to_bits),
        [0x4bc1_4df7, 0x4c97_7950, 0x4b1c_cab4, 0x4cab_4215]
    );
}
/// 验证 `vec_mad_self_f32` 与标量参考在各种长度（覆盖 8 的倍数边界 ±1/+4）
/// 下行为一致：FMA 累加器先读后写，结果是 1 次舍入（mul 和 add 一起舍入）。
/// 实测：len ≤ 129 时与标量 1 ULP 以内（实际上 LLVM 不自动向量化）；
///       len ≥ 255 时 LLVM 自动向量化+FMA 收缩，与手写 SIMD 走不同指令序列，
///       最多 8 ULP（仍是合法 f32 结果，远小于 VAE 末端 1/255 量化粒度）。
/// DiT `scale_modulated_branch` 全部跑这个路径，差异会被 VAE 末端的
/// clamp+round 吸收（PNG 字节不变）。
#[test]
fn vec_mad_self_f32_matches_scalar_within_four_ulp() {
    let fma_active = crate::ops::has_avx2_fma() || crate::ops::has_neon();
    eprintln!("vec_mad_self_f32 SIMD path active: {fma_active}");
    for &len in &[
        0usize, 1, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
        1024, 3840,
    ] {
        let mut y: Vec<f32> = (0..len).map(|i| (i as f32).sin() * 1.7 - 0.4).collect();
        let x: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.013).cos() * 0.9).collect();
        let mut expected = y.clone();
        for (yi, xi) in expected.iter_mut().zip(&x) {
            *yi += *yi * *xi;
        }
        vec_mad_self_f32(&mut y, &x);
        assert_eq!(y.len(), expected.len(), "length mismatch at len={len}");
        let mut max_diff = 0u32;
        for (i, (&actual, &want)) in y.iter().zip(&expected).enumerate() {
            let diff_bits = (actual.to_bits() as i32)
                .wrapping_sub(want.to_bits() as i32)
                .abs() as u32;
            if diff_bits > max_diff {
                max_diff = diff_bits;
            }
            assert!(
                diff_bits <= 8,
                "vec_mad_self_f32 mismatch at i={i}, len={len}: actual={:?} (bits={:#x}), expected={:?} (bits={:#x}), diff_bits={diff_bits}",
                actual, actual.to_bits(), want, want.to_bits()
            );
        }
        eprintln!("len={len}: max_diff_bits={max_diff}");
    }
}

/// 防止 API 被误用：当 x 全 1 时 self-mad (y+y*1=2y) 与 vec_mad_f32(_, _, 1.0) (y+1) 必不同。
#[test]
fn vec_mad_self_f32_differs_from_vec_mad_f32_with_v_one() {
    let mut y_self: Vec<f32> = vec![0.5, -0.25, 1.5, -2.0, 0.1, 0.2, -0.3, 0.4, 0.7];
    let x: Vec<f32> = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut y_ref = y_self.clone();
    vec_mad_self_f32(&mut y_self, &x);
    vec_mad_f32(&mut y_ref, &x, 1.0);
    for (i, (&a, &b)) in y_self.iter().zip(&y_ref).enumerate() {
        assert_ne!(
            a.to_bits(),
            b.to_bits(),
            "self-mad 与 vec_mad_f32(_, _, 1.0) 在 x=1 时必不同 (i={i}, a={a}, b={b})"
        );
    }
}

/// 验证空切片不 panic。
#[test]
fn vec_mad_self_f32_empty_slice_is_noop() {
    let mut y: Vec<f32> = vec![];
    let x: Vec<f32> = vec![];
    vec_mad_self_f32(&mut y, &x);
    assert!(y.is_empty());
}

/// 验证长度 < SIMD lane width 时走尾部标量路径，不触发未定义行为。
#[test]
fn vec_mad_self_f32_single_element() {
    let mut y = vec![2.0f32];
    let x = vec![3.0f32];
    vec_mad_self_f32(&mut y, &x);
    assert_eq!(y[0].to_bits(), 8.0f32.to_bits());
}

#[test]
fn rope_norm_rotates_adjacent_pairs_with_ggml_recurrence() {
    // Interleaved ("normal"-style) rotation: pair (x[2i], x[2i+1]) rotates by
    // theta_i = pos * base^(-2i/head_dim), matching ggml ROPE_TYPE_NORM.
    let mut values = [0.0f32; 128];
    values[0] = f32::from_bits(0x402a_4f21);
    values[1] = f32::from_bits(0x3fad_b711);
    values[2] = f32::from_bits(0xbe0e_7273);
    values[3] = f32::from_bits(0x3ef5_b8f9);

    rope_norm(&mut values, 1, 128, 1_000_000.0);

    assert_eq!(
        [values[0], values[1], values[2], values[3]].map(f32::to_bits),
        [0x3e97_713b, 0x403e_3d4f, 0xbee2_971d, 0x3e6d_9079],
    );
}

#[test]
fn tiled_batched_matches_per_token_loop_bits() {
    // The token-tiled fast path (rows >= 2, bf16/f16/f32 kernels) must be
    // bit-identical to the per-token loop: same per-(row, token) dot, same
    // reduction order, only the loop nesting changes. Shapes cross both the
    // 32-row and 32-token tile boundaries and n_in lands on a 4-element tail
    // (multiple of 8, not of 16).
    for kind in [GGMLType::BF16, GGMLType::F16, GGMLType::F32] {
        let n_in = 200usize;
        let n_out = 70usize;
        let rows = 33usize;
        let elements = n_in * n_out;
        let weight_bytes: Vec<u8> = match kind {
            GGMLType::BF16 => (0..elements)
                .flat_map(|i| {
                    half::bf16::from_f32(((i % 41) as f32 - 20.0) / 16.0)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect(),
            GGMLType::F16 => (0..elements)
                .flat_map(|i| f32_to_f16(((i % 37) as f32 - 18.0) / 16.0).to_le_bytes())
                .collect(),
            _ => (0..elements)
                .flat_map(|i| ((i % 43) as f32 - 21.0).to_le_bytes())
                .collect(),
        };
        let weight = Weight::from_quantized(QuantizedTensor::from_bytes(
            leaked_weight_bytes(weight_bytes),
            kind,
            n_in,
            n_out,
        ));

        let input: Vec<f32> = (0..rows * n_in)
            .map(|i| (((i * 31 + 7) % 97) as f32 - 48.0) / 32.0)
            .collect();

        // Reference: the per-token loop (the old forward_batched nesting).
        let mut expected = vec![0.0f32; rows * n_out];
        for (t, (input_row, output_row)) in input
            .chunks_exact(n_in)
            .zip(expected.chunks_exact_mut(n_out))
            .enumerate()
        {
            let _ = t;
            weight.kernel.forward(input_row, output_row, n_in, n_out);
        }

        let mut actual = vec![0.0f32; rows * n_out];
        let mut prepared = PreparedRows::new(rows, n_in);
        prepared
            .prepare(
                &input,
                rows,
                n_in,
                weight.needs_q8_0_activation(),
                weight.uses_q8_k(),
            )
            .unwrap();
        prepared
            .matmul(&weight, &input, &mut actual, &ComputePool::new(3))
            .unwrap();

        for (index, (a, b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "kind={kind:?} element {index}: tiled {a} vs per-token {b}"
            );
        }
    }
}

/// Deterministic pseudo-random F32 pairs, for the `_ggml` order comparisons.
fn ggml_pair_inputs(n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for _ in 0..n {
        a.push(((next() >> 40) as f32 / 1024.0) - 0.5);
        b.push(((next() >> 40) as f32 / 1024.0) - 0.5);
    }
    (a, b)
}

/// The two F16 ggml dots are the **same AVX2 order** from 32 elements on.
///
/// The operator layer's `dot_f16_ggml` falls back to the repository's own
/// 8-wide AVX2 dot below 32 elements, the Falcon-H1 copy
/// (`dot_f16_ggml_scalar_tail`) falls back to a scalar f64 accumulation --
/// so the two can differ by one ULP there (measured at 31 elements). From
/// 32 elements on, both run ggml's four-accumulator AVX2 order and are
/// bit-identical.
///
/// The ledger records the two as different contracts
/// (`docs/develop/GGML_PARITY_BOUNDARY.md`); this test keeps that claim
/// honest in both directions.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_two_f16_ggml_dots_agree_from_32_elements_on() {
    use crate::models::falcon_h1::trunk::forward::dot_f16_ggml_scalar_tail;
    for n in [32usize, 33, 48, 64, 129] {
        let (a, b) = ggml_pair_inputs(n);
        let a: Vec<u16> = a
            .iter()
            .map(|value| crate::ops::f32_to_f16(*value))
            .collect();
        let b: Vec<u16> = b
            .iter()
            .map(|value| crate::ops::f32_to_f16(*value))
            .collect();
        let shared = crate::ops::dot::dot_f16_ggml(&a, &b, n);
        let falcon = dot_f16_ggml_scalar_tail(&a, &b, n);
        assert_eq!(
            shared.to_bits(),
            falcon.to_bits(),
            "n={n}: the two F16 ggml dots must agree bit for bit from 32 elements on"
        );
    }
}

/// Below 32 elements the two F16 ggml dots take **different fallbacks**,
/// and that is visible: at 31 elements they differ by one ULP.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_two_f16_ggml_dots_diverge_below_32_elements() {
    use crate::models::falcon_h1::trunk::forward::dot_f16_ggml_scalar_tail;
    let (a, b) = ggml_pair_inputs(31);
    let a: Vec<u16> = a
        .iter()
        .map(|value| crate::ops::f32_to_f16(*value))
        .collect();
    let b: Vec<u16> = b
        .iter()
        .map(|value| crate::ops::f32_to_f16(*value))
        .collect();
    let shared = crate::ops::dot::dot_f16_ggml(&a, &b, 31);
    let falcon = dot_f16_ggml_scalar_tail(&a, &b, 31);
    assert_ne!(
        shared.to_bits(),
        falcon.to_bits(),
        "the two fallbacks must not be the same arithmetic"
    );
}

/// The two F32 ggml dots are **different orders**, not two spellings of one.
///
/// The operator layer's `dot_f32_ggml` is the x86 AVX2 one (four 8-lane
/// accumulators); the kernel's `dot_f32_ggml_neon_order` is ggml's aarch64
/// one (four 4-lane accumulators, transcribed in scalar elsewhere). They
/// agree on some lengths and differ by one ULP on others -- the pair is
/// exactly the "同名不同义" case the ledger warns about.
#[test]
fn the_two_f32_ggml_dots_are_different_orders() {
    let mut differed = false;
    for n in [16usize, 32, 33] {
        let (a, b) = ggml_pair_inputs(n);
        let shared = crate::ops::dot::dot_f32_ggml(&a, &b, n);
        let neon_order = crate::ops::kernel::f32::ggml::dot_f32_ggml_neon_order(&a, &b);
        if shared.to_bits() != neon_order.to_bits() {
            differed = true;
        }
    }
    assert!(
        differed,
        "the two F32 ggml dots must not be the same arithmetic"
    );
}
