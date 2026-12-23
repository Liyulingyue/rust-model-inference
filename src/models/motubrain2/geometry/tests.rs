use super::*;

#[test]
fn da3_profile_geometry_shape_has_only_global_features_and_bounded_rows() {
    let released = [10, 12, 14, 16, 18, 20, 22, 24];
    assert_eq!(geometry_grid(3, &released, [280, 504]).unwrap(), [20, 36]);
    assert!(geometry_grid(3, &[8], [280, 504]).is_err());
    assert!(geometry_grid(3, &[9], [280, 504]).is_err());
    assert!(geometry_grid(3, &[24], [280, 505]).is_err());
    assert!(geometry_grid(3, &[24], [usize::MAX; 2]).is_err());
    assert!(geometry_grid(3, &[24], [518, 700]).is_err());
    assert!(geometry_grid(0, &[24], [280, 504]).is_err());
}

#[test]
fn da3_reference_selection_balances_similarity_norm_and_variance() {
    // PyTorch saddle_balanced returns original view 2 for these class tokens.
    let classes = [
        [-2.0, 1.5, 0.25, 2.0],
        [-1.0, 3.0, 2.0, 1.0],
        [0.1, 9.0, 1.0, -1.0],
    ];
    let classes = classes.iter().map(|row| row.as_slice()).collect::<Vec<_>>();
    assert_eq!(reference_view(&classes), 2);
    assert_eq!(reference_view(&classes[..2]), 0);
    assert_eq!(reference_view(&[classes[0]; 3]), 0);
}

#[test]
#[ignore = "requires the released DA3 checkpoint"]
fn da3_released_checkpoint_selects_reference_before_block_eight() {
    let model = std::path::PathBuf::from(std::env::var_os("RMI_DA3_MODEL").unwrap());
    let encoder =
        GeometryEncoder::open(&model, Arc::new(ComputePool::new(2)), ComputePolicy::Cpu).unwrap();
    let frames = [
        [
            37, 203, 204, 235, 133, 71, 140, 79, 237, 72, 192, 252, 255, 144, 134, 137, 129, 25,
        ],
        [
            178, 139, 50, 20, 252, 68, 254, 234, 215, 101, 156, 215, 146, 157, 233, 212, 142, 241,
        ],
        [
            247, 137, 1, 222, 7, 128, 96, 63, 60, 86, 61, 209, 141, 22, 8, 233, 57, 216,
        ],
    ]
    .map(|rgb| RgbImage::from_raw(3, 2, rgb.to_vec()).unwrap());
    let patches = encoder.encode(&frames, &[10], [14, 28]).unwrap();
    assert_eq!(patches[0].len(), 6);
    // The pinned F32 oracle selects camera zero after seven completed blocks.
    // Selecting after eight instead makes camera one the reference.
    for (row, channel, expected) in [
        (0, 1, 0.01653955),
        (0, 711, 0.6726800),
        (2, 1, 0.1807060),
        (2, 123, -0.11888849),
        (4, 2, 1.3102098),
        (4, 369, -0.61415213),
    ] {
        let actual = patches[0][row][channel];
        assert!(
            (actual - expected).abs() < 4e-4,
            "patch {row} channel {channel}: {actual} vs {expected}"
        );
    }
}

#[test]
#[ignore = "requires the released DA3 checkpoint and official preprocessed Astribot fixture"]
fn da3_released_checkpoint_matches_official_geometry_features() {
    let policy = match std::env::var("RMI_DA3_COMPUTE").as_deref() {
        Ok("vulkan") => ComputePolicy::Vulkan,
        Ok("auto") => ComputePolicy::Auto,
        _ => ComputePolicy::Cpu,
    };
    let model = std::path::PathBuf::from(std::env::var_os("RMI_DA3_MODEL").unwrap());
    let fixture = std::path::PathBuf::from(std::env::var_os("RMI_DA3_FIXTURE").unwrap());
    let frames: Vec<RgbImage> = (0..3)
        .map(|i| {
            image::open(fixture.join(format!("{i}.png")))
                .unwrap()
                .into_rgb8()
        })
        .collect();
    let layers = [10, 12, 14, 16, 18, 20, 22, 24];
    let threads = std::env::var("RMI_DA3_THREADS")
        .ok()
        .and_then(|n| n.parse().ok())
        .unwrap_or(4);
    let start = std::time::Instant::now();
    let encoder =
        GeometryEncoder::open(&model, Arc::new(ComputePool::new(threads)), policy).unwrap();
    let loaded = start.elapsed();
    let encoded = encoder.encode(&frames, &layers, [280, 504]).unwrap();
    eprintln!("DA3 load {loaded:?}, encode {:?}", start.elapsed() - loaded);

    let oracle = SafetensorSource::open(&[fixture.join("features.safetensors")]).unwrap();
    let expected = load_float_values(&oracle, "features", &[WIDTH as u64, 2160, 8]).unwrap();
    assert_eq!(encoded.len(), 8);
    for ((layer, patches), expected) in layers
        .into_iter()
        .zip(encoded)
        .zip(expected.chunks_exact(2160 * WIDTH))
    {
        assert_eq!(patches.len(), 2160);
        assert!(patches.iter().all(|row| row.len() == WIDTH));
        let mut errors_sq = 0.0;
        let mut oracle_sq = 0.0;
        let mut max_abs = 0.0f64;
        for (actual, expected) in patches.into_iter().flatten().zip(expected) {
            assert!(actual.is_finite() && expected.is_finite());
            let error = (f64::from(actual) - f64::from(*expected)).abs();
            max_abs = max_abs.max(error);
            errors_sq += error * error;
            oracle_sq += f64::from(*expected).powi(2);
        }
        let relative_rmse = (errors_sq / oracle_sq).sqrt();
        eprintln!("layer {layer}: max abs {max_abs:.8}, relative RMSE {relative_rmse:.8}");
        assert!(
            max_abs < 0.003 && relative_rmse < 4e-4,
            "DA3 layer {layer} outside F32 gate"
        );
    }
}
