use super::*;

#[test]
fn prompt_layout_errors_are_invalid_input() {
    let tokenizer = serde_json::json!({
        "model": {
            "type": "WordLevel",
            "vocab": { "<unk>": 0, "<framePatch>": 157175 },
            "unk_token": "<unk>"
        },
        "pre_tokenizer": { "type": "WhitespaceSplit" }
    });
    let tokenizer = Tokenizer::from_bytes(tokenizer.to_string()).unwrap();
    let duplicate = text::PromptTokens::new(&tokenizer, "<IMAGE><IMAGE>", Some([2, 2]));
    let video = text::PromptTokens::new(&tokenizer, "A <framePatch> example", None);

    assert!(
        matches!(duplicate, Err(GenerateError::InvalidInput(message)) if message.contains("one reference"))
    );
    assert!(
        matches!(video, Err(GenerateError::InvalidInput(message)) if message.contains("still-image"))
    );
    assert!(text::PromptTokens::new(&tokenizer, "A paper fox", None).is_ok());
}

#[test]
fn aspect_buckets_match_the_design_profile() {
    let options = Options {
        width: 2560,
        height: 1440,
        ..Options::default()
    };
    assert_eq!(options.generation_shape().unwrap().internal, [1440, 2560]);
    assert_eq!(
        Options {
            width: 1280,
            height: 720,
            ..options
        }
        .generation_shape()
        .unwrap()
        .internal,
        [720, 1280]
    );
    assert!(Options {
        width: 4096,
        height: 512,
        ..options
    }
    .generation_shape()
    .is_err());
    assert_eq!(edit_shape(1600, 900).internal, [720, 1280]);
    assert_eq!(edit_shape(1000, 800).output, [896, 1120]);
}

#[test]
fn noise_uses_the_internal_bucket_in_both_modes() {
    let options = Options::default().with_resolution(1280).unwrap();
    assert_eq!(options.generation_shape().unwrap().output, [1280, 1280]);
    assert_eq!(options.noise_len(None).unwrap(), 16 * 128 * 128);

    let reference = DynamicImage::new_rgba8(160, 90);
    assert_eq!(Options::default().noise_len(None).unwrap(), 16 * 256 * 256);
    assert_eq!(
        Options::default().noise_len(Some(&reference)).unwrap(),
        16 * 90 * 160
    );
}

#[test]
fn scheduler_matches_pinned_diffusers() {
    // inclusionAI/Ming-Image d5615110 sets sigma_min = 0 before calling
    // retrieve_timesteps. The fixtures include the zero appended by Diffusers 0.36.0.
    assert_eq!(sigmas(1), [1.0, 0.0]);
    assert_eq!(sigmas(3), [1.0, 0.85714287, 0.0, 0.0]);
    assert_eq!(sigmas(12)[10..], [0.375, 0.0, 0.0]);
}

#[test]
fn seeded_noise_matches_torch_cpu_within_tolerance() {
    let mut noise = vec![0.0; 16 * 128 * 128];
    TorchMt19937::new(42).fill_normal_torch_cpu(&mut noise);
    // PyTorch 2.10.0 CPU randn for [1, 16, 128, 128], seed 42.
    #[cfg(target_arch = "x86_64")]
    let avx2 =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let avx2 = false;
    for (index, default, vector) in [
        (0, 1.926_915, 1.926_915_3),
        (8, -0.752_136_2, -0.752_135_3),
        (85_210, -0.243_761_72, -0.243_759_51),
        (251_758, -0.906_418_4, -0.906_416_3),
        (209_580, -0.207_016_94, -0.207_014_92),
        (119_955, 1.172_2, 1.172_201_9),
        (262_143, -2.329_417_2, -2.329_417_2),
    ] {
        let expected = if avx2 { vector } else { default };
        assert!((noise[index] - expected).abs() <= 1e-6, "noise[{index}]");
    }
}

#[test]
fn rgba_quantization_keeps_alpha_and_rounds_ties_even() {
    let image = rgba(&[-1.0, 1.0, 0.0, -1.0], [1, 1]).unwrap();
    assert_eq!(image.as_raw(), &[0, 255, 128, 0]);
    assert_eq!(
        rgba(&[-2.0, 2.0, 0.0, 0.0], [1, 1]).unwrap().as_raw(),
        &[0, 255, 128, 128]
    );
    assert!(rgba(&[0.0, 1.0, f32::NAN, 1.0], [1, 1]).is_err());
}

#[test]
fn reference_resize_matches_pillow_and_bf16_input() {
    let pixels = RgbaImage::from_raw(2, 1, vec![255, 0, 0, 0, 0, 0, 255, 255]).unwrap();
    let image = DynamicImage::ImageRgba8(pixels);
    let resized = resize_reference(&image, [1, 3]);
    assert_eq!(&resized[..3], &[-1.0; 3]);
    assert_eq!(&resized[6..9], &[-1.0, 1.0, 1.0]);
    assert!((resized[10] - 0.003_936_767_6).abs() <= 1e-6);
    assert_eq!([resized[9], resized[11]], [-1.0, 1.0]);
    assert_eq!(resize_reference(&image, [1, 2])[0], 1.0);

    let image = DynamicImage::ImageRgba8(RgbaImage::from_pixel(
        1,
        1,
        image::Rgba([64, 191, 250, 128]),
    ));
    let expected = [-0.498_046_88, 0.498_046_88, 0.960_937_5, 0.003_936_767_6];
    for (got, want) in resize_reference(&image, [1, 1]).iter().zip(expected) {
        assert!((got - want).abs() <= 1e-6);
    }
}

#[cfg(feature = "parity-trace")]
#[test]
#[ignore = "requires the released Ming Image weights and same-input official F32 stage traces"]
fn same_input_dit_and_vae_match_the_f32_oracle() {
    let env_path = |name| std::path::PathBuf::from(std::env::var_os(name).unwrap());
    let model = env_path("RMI_MING_MODEL");
    let text = env_path("RMI_MING_ORACLE_TEXT");
    let sample = env_path("RMI_MING_ORACLE_DIFFUSION");
    let read =
        |root: &Path, name| crate::app::read_f32_file(&root.join(format!("{name}.f32"))).unwrap();
    let shape: Vec<usize> = std::fs::read_to_string(sample.join("initial_noise.shape"))
        .unwrap()
        .split_whitespace()
        .map(|dimension| dimension.parse().unwrap())
        .collect();
    let &[LATENT_CHANNELS, height, width] = shape.as_slice() else {
        panic!("expected an official CHW noise trace, got {shape:?}");
    };

    let (sources, _) = Sources::open(&model, None).unwrap();
    let pool = Arc::new(ComputePool::new(
        std::env::var("RMI_MING_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|&threads| threads > 0)
            .unwrap_or(8),
    ));
    let condition = Condition {
        connector: read(&text, "text_connector"),
        direct: read(&text, "text_direct"),
    };
    let policy = match std::env::var("RMI_MING_COMPUTE")
        .as_deref()
        .unwrap_or("cpu")
    {
        "cpu" => ComputePolicy::Cpu,
        "auto" => ComputePolicy::Auto,
        "vulkan" => ComputePolicy::Vulkan,
        other => panic!("unknown compute mode {other}"),
    };
    let _scope = policy.configure_cli().unwrap();
    let noise = read(&sample, "initial_noise");
    let dit = dit::Dit::load(&sources.transformer).unwrap();
    let velocity = dit
        .predict(
            &pool,
            policy,
            &noise,
            None,
            [height, width],
            &condition,
            0.0,
        )
        .unwrap();
    assert_tensor_close(&velocity, &read(&sample, "dit_velocity"), 0.9995, 0.03);
    let sigmas = read(&sample, "sigmas");
    let [first, last] = sigmas.as_slice() else {
        panic!("expected a one-step reference schedule, got {sigmas:?}");
    };
    let mut latent = noise;
    for (value, velocity) in latent.iter_mut().zip(velocity) {
        *value -= (last - first) * velocity;
    }
    assert_tensor_close(&latent, &read(&sample, "latent_0"), 0.9995, 0.03);
    let vae = vae::Vae::load(&sources.vae).unwrap();
    let decoded = vae
        .decode(&pool, &read(&sample, "latent_0"), [height, width])
        .unwrap();
    assert_tensor_close(&decoded, &read(&sample, "vae.decoder.output"), 0.997, 0.08);
}

#[cfg(feature = "parity-trace")]
pub(super) fn assert_tensor_close(
    actual: &[f32],
    expected: &[f32],
    min_cos: f64,
    max_rel_rmse: f64,
) {
    assert_eq!(actual.len(), expected.len());
    let (aa, bb, ab, err) =
        actual
            .iter()
            .zip(expected)
            .fold((0.0, 0.0, 0.0, 0.0), |(aa, bb, ab, err), (&a, &b)| {
                let (a, b) = (f64::from(a), f64::from(b));
                (aa + a * a, bb + b * b, ab + a * b, err + (a - b).powi(2))
            });
    let (cosine, relative_rmse) = (ab / (aa * bb).sqrt(), (err / bb).sqrt());
    eprintln!("cosine={cosine:.8}, relative_rmse={relative_rmse:.8}");
    assert!(cosine >= min_cos && relative_rmse <= max_rel_rmse);
}
