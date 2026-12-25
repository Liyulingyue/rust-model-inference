//! Image super-resolution CLI, plus the image codec used by HTTP.
use super::CliOptions;
use crate::models::diffusion::kandinsky_imagesr::{Model, Options};
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use moxcms::{ColorProfile, DataColorSpace, Layout, RenderingIntent, TransformOptions};
use std::io::{Cursor, Read};
use std::path::Path;

pub(super) const IMAGE_BYTES: usize = 16 * 1024 * 1024;

fn params(o: &CliOptions) -> Options {
    Options {
        upscale_factor: o
            .upscale_factor
            .unwrap_or(Options::default().upscale_factor),
        creativity: o.creativity,
        one_step_t: o.one_step_t,
    }
}

pub(super) fn validate(o: &CliOptions) -> Result<(), String> {
    for flag in &o.supplied_flags {
        if !matches!(
            flag.as_str(),
            "--image-upscale" | "--model" | "--vae" | "--compute" | "--gpu" | "--threads"
        ) && !(o.serve && flag == "--serve")
            && !(!o.serve
                && matches!(
                    flag.as_str(),
                    "--image"
                        | "--out"
                        | "--overwrite"
                        | "--upscale-factor"
                        | "--creativity"
                        | "--one-step-t"
                ))
        {
            return Err(format!(
                "{flag} cannot be used with --image-upscale in this mode"
            ));
        }
    }
    if o.model.as_os_str().is_empty() {
        return Err("--image-upscale requires --model".into());
    }
    if !o.serve
        && (o.image.is_none()
            || o.out
                .as_deref()
                .and_then(Path::extension)
                .is_none_or(|ext| ext != "png"))
    {
        return Err("--image-upscale requires --image and --out <image.png>".into());
    }
    params(o).validate()?;
    o.validate_compute_mode()?;
    o.compute_policy().check_build()
}

pub(super) fn load(o: &CliOptions) -> Result<Model, String> {
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    let threads = super::resolve_thread_count(o.threads, available);
    Model::open(&o.model, o.vae.as_deref(), threads, o.compute_policy())
}

fn convert_to_srgb(image: &DynamicImage, icc_profile: &[u8]) -> Result<RgbImage, String> {
    let profile = ColorProfile::new_from_slice(icc_profile)
        .map_err(|e| format!("Invalid ICC profile: {e}"))?;
    let (input, layout) = match (profile.color_space, image.color().has_color()) {
        (DataColorSpace::Rgb, true) => (image.to_rgb8().into_raw(), Layout::Rgb),
        (DataColorSpace::Gray, false) => (image.to_luma8().into_raw(), Layout::Gray),
        _ => {
            return Err(format!(
                "Unsupported ICC profile color space {:?} for {:?} image",
                profile.color_space,
                image.color()
            ));
        }
    };
    let transform = profile
        .create_transform_8bit(
            layout,
            &ColorProfile::new_srgb(),
            Layout::Rgb,
            TransformOptions {
                rendering_intent: RenderingIntent::RelativeColorimetric,
                ..Default::default()
            },
        )
        .map_err(|e| format!("Create ICC profile conversion to sRGB: {e}"))?;
    let mut rgb = RgbImage::new(image.width(), image.height());
    transform
        .transform(&input, &mut rgb)
        .map_err(|e| format!("Apply ICC profile conversion to sRGB: {e}"))?;
    Ok(rgb)
}

pub(super) fn decode(bytes: &[u8], options: Options) -> Result<RgbImage, String> {
    decode_with_limits(bytes, options, false)
}

pub(super) fn decode_http(bytes: &[u8], options: Options) -> Result<RgbImage, String> {
    decode_with_limits(bytes, options, true)
}

fn decode_with_limits(bytes: &[u8], options: Options, http: bool) -> Result<RgbImage, String> {
    if bytes.len() > IMAGE_BYTES {
        return Err("Image exceeds the 16 MiB input limit".into());
    }
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    let (width, height) = decoder.dimensions();
    if http {
        options.validate_http(width, height)?;
    } else {
        options.dimensions(width, height)?;
    }
    let orientation = decoder.orientation().map_err(|e| e.to_string())?;
    let profile = decoder
        .icc_profile()
        .map_err(|e| format!("Read embedded ICC profile: {e}"))?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    image.apply_orientation(orientation);
    match profile {
        Some(profile) => convert_to_srgb(&image, &profile),
        None => Ok(image.into_rgb8()),
    }
}

pub fn run_cli(o: &CliOptions) -> Result<(), String> {
    validate(o)?;
    let out = o.out.as_deref().unwrap();
    if out.exists() && !o.overwrite {
        return Err(format!(
            "Output {} exists; use --overwrite to replace it",
            out.display()
        ));
    }
    let image = o.image.as_deref().unwrap();
    let read: Box<dyn Read> = if image == Path::new("-") {
        Box::new(std::io::stdin().lock())
    } else {
        Box::new(std::fs::File::open(image).map_err(|e| format!("Read {}: {e}", image.display()))?)
    };
    let mut bytes = Vec::new();
    read.take(IMAGE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let options = params(o);
    let image = decode(&bytes, options)?;
    let _compute = o.compute_policy().configure_cli()?;
    let rgb = load(o)?.upscale(&image, options)?;
    super::write_png_atomically(out, &rgb, o.overwrite)?;
    println!(
        "Image super-resolution wrote {}x{} to {}",
        rgb.width,
        rgb.height,
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageEncoder;

    #[test]
    fn decodes_profiled_images_in_srgb() {
        use image::ExtendedColorType::{Rgb8, L8};
        let pixels = [192_u8, 100, 64, 64, 128, 212, 36, 180, 132];
        let gray = [64_u8, 128, 192];
        // Pillow's relative-colorimetric Display P3 to sRGB conversion.
        let expected_p3 = [206, 93, 53, 32, 130, 219, 0, 183, 128];
        for (color, input, profile, expected) in [
            (Rgb8, pixels.as_slice(), None, pixels),
            (
                Rgb8,
                pixels.as_slice(),
                Some(ColorProfile::new_srgb()),
                pixels,
            ),
            (
                Rgb8,
                pixels.as_slice(),
                Some(ColorProfile::new_display_p3()),
                expected_p3,
            ),
            (
                L8,
                gray.as_slice(),
                Some(ColorProfile::new_gray_with_gamma(1.0)),
                [137, 137, 137, 188, 188, 188, 225, 225, 225],
            ),
        ] {
            let mut bytes = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
            let tolerance = u8::from(profile.is_some());
            if let Some(profile) = profile {
                encoder.set_icc_profile(profile.encode().unwrap()).unwrap();
            }
            encoder.write_image(input, 3, 1, color).unwrap();
            let decoded = decode(&bytes, Options::default()).unwrap();
            assert_eq!(decoded.dimensions(), (3, 1));
            for (actual, expected) in decoded.into_raw().into_iter().zip(expected) {
                assert!(
                    actual.abs_diff(expected) <= tolerance,
                    "{actual} != {expected}"
                );
            }
        }
    }

    #[test]
    fn rejects_unusable_embedded_icc_profiles() {
        use image::ExtendedColorType::Rgb8;
        for profile in [
            vec![0; 16],
            ColorProfile::new_gray_with_gamma(1.0).encode().unwrap(),
        ] {
            let mut bytes = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut bytes);
            encoder.set_icc_profile(profile).unwrap();
            encoder.write_image(&[192, 100, 64], 1, 1, Rgb8).unwrap();
            let error = decode(&bytes, Options::default())
                .expect_err("an unusable ICC profile should reject the image");
            assert!(error.contains("ICC profile"), "{error}");
        }
    }

    #[test]
    fn http_decode_applies_the_output_limit_before_decoding_pixels() {
        use image::ExtendedColorType::Rgb8;
        let mut bytes = Vec::new();
        let encoder = image::codecs::png::PngEncoder::new(&mut bytes);
        encoder
            .write_image(&vec![0; 1025 * 1024 * 3], 1025, 1024, Rgb8)
            .unwrap();
        let error = decode_http(&bytes, Options::default()).unwrap_err();
        assert!(error.contains("16 Mi output pixels"), "{error}");
        assert!(decode(&bytes, Options::default()).is_ok());
    }

    #[test]
    fn validates_mode_and_strength_before_loading() {
        let parse = |extra: &[&str]| {
            let args = [
                "rmi",
                "--image-upscale",
                "--model",
                "model",
                "--image",
                "-",
                "--out",
                "o.png",
            ];
            let args = args
                .iter()
                .chain(extra)
                .map(|s| s.to_string())
                .collect::<Vec<_>>();
            super::super::parse_cli_options(&args).unwrap()
        };
        assert!(validate(&parse(&["--upscale-factor", "2", "--creativity", "3"])).is_ok());
        assert!(validate(&parse(&["--upscale-factor", "3"])).is_err());
        assert!(validate(&parse(&["--tts"])).is_err());
        assert!(validate(&parse(&["--prompt", "--image-upscale"])).is_err());
        assert!(validate(&parse(&["--serve"])).is_err());
    }
}
