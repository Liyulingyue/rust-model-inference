//! Image super-resolution CLI, plus the image codec used by HTTP.
use super::CliOptions;
use crate::models::diffusion::kandinsky_imagesr::{Model, Options};
use image::{ImageDecoder, ImageReader, RgbImage};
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

pub(super) fn decode(bytes: &[u8], options: Options) -> Result<RgbImage, String> {
    if bytes.len() > IMAGE_BYTES {
        return Err("Image exceeds the 16 MiB input limit".into());
    }
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?
        .into_decoder()
        .map_err(|e| e.to_string())?;
    let (width, height) = decoder.dimensions();
    options.dimensions(width, height)?;
    let orientation = decoder.orientation().map_err(|e| e.to_string())?;
    let mut image = image::DynamicImage::from_decoder(decoder).map_err(|e| e.to_string())?;
    image.apply_orientation(orientation);
    // shortcut: treat decoded RGB values as sRGB until the image stack supports embedded ICC transforms.
    Ok(image.to_rgb8())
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
