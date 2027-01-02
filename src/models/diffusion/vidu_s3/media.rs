//! Image and context-video preprocessing for Vidu-S3-VTuber.

use std::io::Cursor;
use std::path::PathBuf;
use std::process::Command;

use image::{DynamicImage, ImageDecoder, ImageReader, Rgb, RgbImage};

pub const FPS: usize = 24;
pub const MAX_IMAGE_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_VIDEO_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_DECODED_VIDEO_BYTES: usize = 512 * 1024 * 1024;
const MAX_PIXELS: u64 = 64 * 1024 * 1024;

pub fn decode_image(bytes: &[u8]) -> Result<RgbImage, String> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err("Vidu image must be between 1 byte and 16 MiB".into());
    }
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| error.to_string())?
        .into_decoder()
        .map_err(|error| error.to_string())?;
    let (width, height) = decoder.dimensions();
    checked_pixels(width, height, "Vidu image")?;
    let orientation = decoder.orientation().map_err(|error| error.to_string())?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(|error| error.to_string())?;
    image.apply_orientation(orientation);
    if !image.color().has_alpha() {
        return Ok(image.to_rgb8());
    }
    let rgba = image.to_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let pixel = rgba.get_pixel(x, y);
        let alpha = pixel[3] as u32;
        let inverse = 255 - alpha;
        Rgb([
            ((pixel[0] as u32 * alpha + 255 * inverse + 127) / 255) as u8,
            ((pixel[1] as u32 * alpha + 255 * inverse + 127) / 255) as u8,
            ((pixel[2] as u32 * alpha + 255 * inverse + 127) / 255) as u8,
        ])
    }))
}

pub fn resize_bicubic(image: &RgbImage, width: u32, height: u32) -> Result<RgbImage, String> {
    if width == 0 || height == 0 || image.width() == 0 || image.height() == 0 {
        return Err("Vidu image resize dimensions must be nonzero".into());
    }
    if image.width() == width && image.height() == height {
        return Ok(image.clone());
    }
    let bytes = crate::models::gemma4::vision::resize_bicubic_pillow(
        image.as_raw(),
        image.width() as usize,
        image.height() as usize,
        width as usize,
        height as usize,
    )?;
    RgbImage::from_raw(width, height, bytes)
        .ok_or_else(|| "Vidu bicubic resize returned an invalid image".into())
}

pub fn reference_dimensions(
    image_width: u32,
    image_height: u32,
    target_width: u32,
    target_height: u32,
) -> Result<(u32, u32), String> {
    if image_width == 0 || image_height == 0 || target_width == 0 || target_height == 0 {
        return Err("Vidu reference dimensions must be nonzero".into());
    }
    let scale = ((target_width as f64 * target_height as f64)
        / (image_width as f64 * image_height as f64))
        .sqrt();
    let width = ((image_width as f64 * scale / 16.0)
        .round_ties_even()
        .max(1.0)
        * 16.0) as u32;
    let height = ((image_height as f64 * scale / 16.0)
        .round_ties_even()
        .max(1.0)
        * 16.0) as u32;
    checked_pixels(width, height, "Vidu reference")?;
    Ok((width, height))
}

pub fn decode_video(bytes: &[u8], max_frames: usize) -> Result<Vec<RgbImage>, String> {
    if bytes.is_empty() || bytes.len() > MAX_VIDEO_BYTES {
        return Err("Vidu context video must be between 1 byte and 64 MiB".into());
    }
    if max_frames == 0 {
        return Err("Vidu context video needs a positive frame limit".into());
    }
    let temporary = TemporaryVideo::new(bytes)?;
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=s=x:p=0",
        ])
        .arg(&temporary.path)
        .output()
        .map_err(|error| format!("Run ffprobe for Vidu context video: {error}"))?;
    if !probe.status.success() {
        return Err(format!(
            "ffprobe failed for Vidu context video: {}",
            String::from_utf8_lossy(&probe.stderr).trim()
        ));
    }
    let dimensions = String::from_utf8(probe.stdout)
        .map_err(|error| format!("ffprobe returned invalid UTF-8: {error}"))?;
    let (width, height) = dimensions
        .trim()
        .split_once('x')
        .ok_or_else(|| format!("ffprobe returned invalid video dimensions: {dimensions:?}"))?;
    let width: u32 = width
        .parse()
        .map_err(|error| format!("Invalid video width: {error}"))?;
    let height: u32 = height
        .parse()
        .map_err(|error| format!("Invalid video height: {error}"))?;
    checked_pixels(width, height, "Vidu context video")?;
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or("Vidu context video frame size overflow")?;
    let decoded_bytes = frame_bytes
        .checked_mul(max_frames)
        .ok_or("Vidu context video decoded size overflow")?;
    if decoded_bytes > MAX_DECODED_VIDEO_BYTES {
        return Err(format!(
            "Vidu context video would decode to more than {} MiB",
            MAX_DECODED_VIDEO_BYTES / (1024 * 1024)
        ));
    }
    let decoded = Command::new("ffmpeg")
        .args(["-v", "error", "-noautorotate", "-i"])
        .arg(&temporary.path)
        .args([
            "-vf",
            &format!("fps={FPS}"),
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()
        .map_err(|error| format!("Run ffmpeg for Vidu context video: {error}"))?;
    if !decoded.status.success() {
        return Err(format!(
            "ffmpeg failed for Vidu context video: {}",
            String::from_utf8_lossy(&decoded.stderr).trim()
        ));
    }
    if decoded.stdout.is_empty() || !decoded.stdout.len().is_multiple_of(frame_bytes) {
        return Err("ffmpeg returned a partial or empty Vidu context video".into());
    }
    decoded
        .stdout
        .chunks_exact(frame_bytes)
        .map(|frame| {
            RgbImage::from_raw(width, height, frame.to_vec())
                .ok_or_else(|| "Failed to construct a Vidu context video frame".to_string())
        })
        .collect()
}

fn checked_pixels(width: u32, height: u32, what: &str) -> Result<(), String> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > MAX_PIXELS {
        return Err(format!(
            "{what} dimensions exceed the supported pixel limit"
        ));
    }
    Ok(())
}

struct TemporaryVideo {
    path: PathBuf,
}

impl TemporaryVideo {
    fn new(bytes: &[u8]) -> Result<Self, String> {
        let path = std::env::temp_dir().join(format!(
            "rmi-vidu-context-{}-{:016x}.mp4",
            std::process::id(),
            rand::random::<u64>()
        ));
        std::fs::write(&path, bytes)
            .map_err(|error| format!("Write temporary Vidu context video: {error}"))?;
        Ok(Self { path })
    }
}

impl Drop for TemporaryVideo {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composites_alpha_onto_white_and_scales_references_to_16() {
        let mut rgba = image::RgbaImage::new(1, 1);
        rgba.put_pixel(0, 0, image::Rgba([0, 0, 0, 128]));
        let mut bytes = Vec::new();
        DynamicImage::ImageRgba8(rgba)
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .unwrap();
        let decoded = decode_image(&bytes).unwrap();
        assert_eq!(decoded.get_pixel(0, 0)[0], 127);
        assert_eq!(reference_dimensions(100, 50, 512, 512).unwrap(), (720, 368));
    }
}
