use super::*;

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
fn scheduler_matches_pinned_diffusers() {
    assert_eq!(sigmas(1), [1.0, 0.0]);
    assert_eq!(sigmas(3), [1.0, 0.85714287, 0.0, 0.0]);
    assert_eq!(sigmas(12)[10..], [0.375, 0.0, 0.0]);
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
