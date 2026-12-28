use super::{Conv, ConvContext, Geometry, Transpose};
use crate::core::thread_pool::ComputePool;

#[test]
fn strided_causal_conv_uses_full_left_pad_and_channel_layout() {
    let conv = Conv::new(
        Geometry::new(2, 1, 4, 2, 1, 1),
        vec![1., 2., 3., 4., -1., -2., -3., -4.],
        vec![0.5],
    );
    let pool = ComputePool::new(2);
    let output = conv
        .apply(
            &pool,
            &[10., 1., 20., 2., 30., 3., 40., 4.],
            &mut ConvContext::default(),
        )
        .unwrap();
    // Real taps 2/3 on the first row, all taps on the second row.
    assert_eq!(output, [99.5, 270.5]);
}

#[test]
fn dilated_depthwise_history_carries_across_short_chunks() {
    let conv = Conv::new(
        Geometry::new(2, 2, 3, 1, 2, 2),
        vec![1., 2., 3., 4., 5., 6.],
        vec![0., 0.],
    );
    let pool = ComputePool::new(2);
    let input = [1., 6., 2., 7., 3., 8., 4., 9., 5., 10.];
    let mut state = ConvContext::default();
    let mut output = Vec::new();
    for chunk in input.chunks_exact(2) {
        output.extend(conv.apply(&pool, chunk, &mut state).unwrap());
    }
    assert_eq!(output, [3., 36., 6., 42., 11., 78., 16., 89., 22., 124.]);
}

#[test]
fn transpose_emits_each_stride_and_carries_the_previous_overlap() {
    // Official ConvTranspose1d storage [input, output, 2 * stride].
    let conv = Transpose::new(2, 1, 2, vec![1., 2., 3., 4., 10., 20., 30., 40.], vec![0.5]);
    let pool = ComputePool::new(2);
    let input = [1., 2., 3., 4.];
    let mut tail = Vec::new();
    let mut output = conv.apply(&pool, &input[..2], &mut tail).unwrap();
    output.extend(conv.apply(&pool, &input[2..], &mut tail).unwrap());
    assert_eq!(output, [21.5, 42.5, 106.5, 170.5]);
    assert_eq!(conv.apply(&pool, &input, &mut Vec::new()).unwrap(), output);
}

#[test]
fn codec_rejects_wrong_geometry_or_missing_named_weights() {
    use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};

    struct Metadata(MetaValue);
    impl TensorSource for Metadata {
        fn metadata(&self, key: &str) -> Option<&MetaValue> {
            (key == "voxcpm2.config.json").then_some(&self.0)
        }
        fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
            None
        }
        fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
            None
        }
    }
    let mut config = serde_json::json!({"audio_vae_config": {
        "encoder_dim": 128, "decoder_dim": 2048, "latent_dim": 64,
        "encoder_rates": [2, 5, 8, 8], "decoder_rates": [8, 6, 5, 2, 2, 2],
        "sample_rate": 16000, "out_sample_rate": 48000,
        "sr_bin_boundaries": [20000, 30000, 40000]
    }});
    let error = |config: &serde_json::Value| {
        super::AudioVae::load(&Metadata(MetaValue::String(config.to_string())))
            .err()
            .expect("fixture deliberately omits tensors")
    };
    assert!(error(&config).contains("audio_vae.encoder.block.0.weight"));
    config["audio_vae_config"]["out_sample_rate"] = 24_000.into();
    assert!(error(&config).contains("audio_vae_config.out_sample_rate"));
}

#[test]
#[ignore = "requires the real VoxCPM2 GGUF and codec_reference.py output"]
fn codec_matches_the_official_f32_encoder_and_causal_decoder() {
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    use std::{path::PathBuf, time::Instant};

    let model = std::env::var_os("VOXCPM2_TEST_MODEL").expect("set VOXCPM2_TEST_MODEL");
    let reference = std::env::var_os("VOXCPM2_CODEC_ORACLE").expect("set VOXCPM2_CODEC_ORACLE");
    let reference = PathBuf::from(reference);
    let source = open_model_source(&PathBuf::from(model), ComponentRole::Llm).unwrap();
    let vae = super::AudioVae::load(source.as_ref()).unwrap();
    let threads = std::env::var("VOXCPM2_CODEC_THREADS")
        .map(|s| s.parse().expect("VOXCPM2_CODEC_THREADS integer"))
        .unwrap_or(4);
    let pool = ComputePool::new(threads);
    let read = |name| {
        let bytes = std::fs::read(reference.join(format!("{name}.f32"))).unwrap();
        assert!(bytes.len().is_multiple_of(4));
        bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let input = read("input-pcm");
    let latents = read("latents");
    let start = Instant::now();
    let encoded = vae.encode(&pool, &input).unwrap();
    eprintln!(
        "rust codec encoder elapsed={:.4}s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(encoded.len(), 20 * 64);
    check("encoder", &encoded, &latents);

    let start = Instant::now();
    let decoded = vae.decode(&pool, &latents).unwrap();
    eprintln!(
        "rust codec decoder elapsed={:.4}s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(decoded.len(), 38_400);
    check("buffered", &decoded, &read("buffered"));

    let start = Instant::now();
    let mut state = super::DecodeState::default();
    let mut streamed = Vec::new();
    for latent_patch in latents.chunks_exact(4 * 64) {
        let chunk = vae.decode_chunk(&pool, latent_patch, &mut state).unwrap();
        assert_eq!(chunk.len(), 7680);
        streamed.extend(chunk);
    }
    eprintln!(
        "rust codec streaming elapsed={:.4}s",
        start.elapsed().as_secs_f64()
    );
    check("streaming", &streamed, &read("streamed"));
    check("streaming vs buffered", &streamed, &decoded);
}

fn check(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}");
    assert!(
        actual.iter().chain(expected).all(|x| x.is_finite()),
        "{name}"
    );
    let mut peak = 0f64;
    let mut squared_error = 0.0;
    let mut actual_energy = 0.0;
    let mut expected_energy = 0.0;
    let mut cross = 0.0;
    for (&a, &b) in actual.iter().zip(expected) {
        let (a, b) = (f64::from(a), f64::from(b));
        peak = peak.max((a - b).abs());
        squared_error += (a - b).powi(2);
        actual_energy += a * a;
        expected_energy += b * b;
        cross += a * b;
    }
    let relative_rmse = (squared_error / expected_energy).sqrt();
    let cosine = cross / (actual_energy * expected_energy).sqrt();
    eprintln!("codec {name} samples={} max_abs={peak:.7e} rel_rmse={relative_rmse:.7e} cosine={cosine:.10}", actual.len());
    // The oracle and SIMD kernels use different F32 reductions. These limits
    // catch channel, phase, or boundary errors without requiring equal bits.
    assert!(
        relative_rmse <= 0.002 && cosine >= 0.99999,
        "{name}: rel_rmse={relative_rmse}, cosine={cosine}"
    );
}
