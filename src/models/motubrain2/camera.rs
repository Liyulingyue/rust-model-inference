//! Released camera profile and bounded inline RGB input.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::{imageops::crop_imm, ImageEncoder, ImageFormat, ImageReader, RgbImage};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;
const MAX_INPUT_SIDE: u32 = 2048;
const MAX_RESIZED_SIDE: u32 = 2048;
const PATCH: u32 = 16;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct View {
    name: String,
    pub source: String,
    pub view_id: usize,
    crop: Option<[f64; 4]>,
    geometry_crop: Option<[f64; 4]>,
    area: Option<u32>,
    size: Option<[u32; 2]>,
    #[serde(default = "patch")]
    multiple: u32,
}

fn patch() -> u32 {
    PATCH
}

impl View {
    pub fn validate(&self) -> Result<(), String> {
        let valid_size = match (self.area, self.size) {
            (Some(area), None) => (PATCH * PATCH..=500_000).contains(&area),
            (None, Some([h, w])) => [h, w].into_iter().all(|side| {
                (PATCH..=MAX_RESIZED_SIDE).contains(&side) && side.is_multiple_of(PATCH)
            }),
            _ => false,
        };
        if self.name.is_empty() || self.multiple != PATCH || !valid_size {
            return Err("Invalid Motubrain camera profile dimensions".into());
        }
        for [x0, y0, x1, y1] in self.crop.into_iter().chain(self.geometry_crop) {
            if !(0.0 <= x0 && x0 < x1 && x1 <= 1.0 && 0.0 <= y0 && y0 < y1 && y1 <= 1.0) {
                return Err("Camera crops need normalized [left, top, right, bottom]".into());
            }
        }
        Ok(())
    }

    pub fn prepare(&self, image: RgbImage) -> Result<(RgbImage, RgbImage), String> {
        let image = crop(image, self.crop)?;
        let ([h, w], [oh, ow]) = match (self.area, self.size) {
            (Some(area), None) => area_resize(image.height(), image.width(), area, self.multiple)?,
            (None, Some(size)) => (size, size),
            _ => return Err("Missing Motubrain camera resize profile".into()),
        };
        if h.max(w) > MAX_RESIZED_SIDE {
            return Err("Camera aspect ratio exceeds the Motubrain resize limit".into());
        }
        let resized = if (w, h) == image.dimensions() {
            image
        } else {
            resize_bicubic(&image, w, h)
        };
        let video = if [h, w] == [oh, ow] {
            resized
        } else {
            crop_imm(&resized, (w - ow) / 2, h - oh, ow, oh).to_image()
        };
        let geometry = crop(video.clone(), self.geometry_crop)?;
        Ok((video, geometry))
    }
}

pub(super) fn read_inline(frame: &str) -> Result<RgbImage, String> {
    if frame.is_empty() || frame.len() > 4 * MAX_FRAME_BYTES.div_ceil(3) {
        return Err("Each camera frame needs at most 8 MiB of PNG or JPEG bytes".into());
    }
    let bytes = STANDARD
        .decode(frame)
        .map_err(|_| "Camera frames must be standard base64 PNG or JPEG".to_string())?;
    if bytes.len() > MAX_FRAME_BYTES {
        return Err("Each camera frame needs at most 8 MiB of PNG or JPEG bytes".into());
    }
    let format = image::guess_format(&bytes).ok();
    let Some(format @ (ImageFormat::Png | ImageFormat::Jpeg)) = format else {
        return Err("Camera frames must be PNG or JPEG".into());
    };
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_INPUT_SIDE);
    limits.max_image_height = Some(MAX_INPUT_SIDE);
    limits.max_alloc = Some(48 * 1024 * 1024);
    reader.limits(limits);
    let image = reader
        .decode()
        .map_err(|e| format!("Cannot decode camera frame within 2048×2048: {e}"))?;
    if !matches!(
        image.color(),
        image::ColorType::L8
            | image::ColorType::La8
            | image::ColorType::Rgb8
            | image::ColorType::Rgba8
    ) {
        return Err("Camera frames require 8-bit color channels".into());
    }
    Ok(image.into_rgb8())
}

#[derive(Debug, Serialize)]
pub(super) struct DecodedView {
    pub source: String,
    pub width: u32,
    pub height: u32,
    pub frames: Vec<String>,
}

pub(super) fn write_inline(frame: &RgbImage) -> Result<String, String> {
    let mut bytes = Vec::new();
    image::codecs::png::PngEncoder::new(&mut bytes)
        .write_image(
            frame.as_raw(),
            frame.width(),
            frame.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| format!("Encode Motubrain PNG: {e}"))?;
    Ok(STANDARD.encode(bytes))
}

fn crop(image: RgbImage, bounds: Option<[f64; 4]>) -> Result<RgbImage, String> {
    let Some([x0, y0, x1, y1]) = bounds else {
        return Ok(image);
    };
    let round = |x: f64, n: u32| (x * f64::from(n)).round_ties_even() as u32;
    let [left, right] = [x0, x1].map(|x| round(x, image.width()));
    let [top, bottom] = [y0, y1].map(|y| round(y, image.height()));
    if right <= left || bottom <= top {
        return Err("Camera crop contains no pixels".into());
    }
    Ok(crop_imm(&image, left, top, right - left, bottom - top).to_image())
}

type Resize = ([u32; 2], [u32; 2]);

fn area_resize(height: u32, width: u32, area: u32, multiple: u32) -> Result<Resize, String> {
    let scale = (f64::from(area) / (f64::from(height) * f64::from(width))).sqrt();
    let mut options = Vec::with_capacity(4);
    for (axis, [length, other_length]) in [[width, height], [height, width]].into_iter().enumerate()
    {
        let ideal = f64::from(length) * scale / f64::from(multiple);
        for n in [ideal.floor(), ideal.ceil()] {
            let size = n.max(1.0) as u32 * multiple;
            let other = ((f64::from(size) * f64::from(other_length) / f64::from(length)) + 0.5)
                .floor() as u32;
            let [h, w] = if axis == 0 {
                [other, size]
            } else {
                [size, other]
            };
            let [oh, ow] = [h, w].map(|dim| dim - dim % multiple);
            if oh != 0 && ow != 0 {
                let pixels = u64::from(h) * u64::from(w);
                let cropped = u64::from(oh) * u64::from(ow);
                let area = u64::from(area);
                let score = (
                    pixels.abs_diff(area),
                    pixels - cropped,
                    cropped.abs_diff(area),
                    pixels,
                );
                options.push((score, ([h, w], [oh, ow])));
            }
        }
    }
    options
        .into_iter()
        .min_by_key(|&(score, _)| score)
        .map(|(_, sizes)| sizes)
        .ok_or_else(|| "Camera area and aspect ratio cannot form a VAE patch".into())
}

// Half-pixel sampling with edge extension and Keys' cubic with a=-0.75.
// DA3 uses the same interpolation for positions but supplies its historical scale.
pub(super) fn cubic_axis(input: usize, output: usize, scale: f32) -> Vec<([usize; 4], [f32; 4])> {
    (0..output)
        .map(|i| {
            let source = scale * (i as f32 + 0.5) - 0.5;
            let base = source.floor();
            let t = source - base;
            let indices =
                [-1, 0, 1, 2].map(|d| (base as isize + d).clamp(0, input as isize - 1) as usize);
            let weights = [1.0 + t, t, 1.0 - t, 2.0 - t].map(cubic);
            (indices, weights)
        })
        .collect()
}

fn cubic(x: f32) -> f32 {
    const A: f32 = -0.75;
    if x <= 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    }
}

pub(super) fn weighted_sum(values: [f32; 4], weights: [f32; 4]) -> f32 {
    values[0] * weights[0]
        + values[1] * weights[1]
        + values[2] * weights[2]
        + values[3] * weights[3]
}

fn resize_bicubic(image: &RgbImage, width: u32, height: u32) -> RgbImage {
    let xs = cubic_axis(
        image.width() as usize,
        width as usize,
        image.width() as f32 / width as f32,
    );
    let ys = cubic_axis(
        image.height() as usize,
        height as usize,
        image.height() as f32 / height as f32,
    );
    RgbImage::from_fn(width, height, |x, y| {
        let (x_indices, x_weights) = xs[x as usize];
        let (y_indices, y_weights) = ys[y as usize];
        image::Rgb([0, 1, 2].map(|channel| {
            let values = y_indices.map(|row| {
                let pixels = x_indices
                    .map(|col| f32::from(image.get_pixel(col as u32, row as u32)[channel]));
                weighted_sum(pixels, x_weights)
            });
            weighted_sum(values, y_weights)
                .round_ties_even()
                .clamp(0.0, 255.0) as u8
        }))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_geometry_and_bounded_inline_frames() {
        assert_eq!(
            area_resize(240, 320, 120_000, 16).unwrap(),
            ([300, 400], [288, 400])
        );
        assert_eq!(
            area_resize(120, 160, 30_000, 16).unwrap(),
            ([144, 192], [144, 192])
        );
        let input = RgbImage::from_fn(2, 3, |x, y| image::Rgb([x as u8, y as u8, 42]));
        assert_eq!(read_inline(&write_inline(&input).unwrap()).unwrap(), input);
        let mut png16 = Cursor::new(Vec::new());
        image::DynamicImage::ImageLuma16(image::ImageBuffer::from_pixel(1, 1, image::Luma([1000])))
            .write_to(&mut png16, ImageFormat::Png)
            .unwrap();
        assert!(read_inline(&STANDARD.encode(png16.get_ref()))
            .unwrap_err()
            .contains("8-bit"));
        let too_wide = RgbImage::new(2049, 1);
        assert!(read_inline(&write_inline(&too_wide).unwrap()).is_err());
        assert!(read_inline("AAAA").is_err());
        assert_eq!(
            crop(input, Some([0.25, 0.0, 0.75, 1.0])).unwrap().width(),
            2
        );
    }

    #[test]
    #[ignore = "requires pinned observation and DA3 RGB fixtures"]
    fn released_profile_pixels_match_torch() {
        use std::path::PathBuf;
        let bundle = PathBuf::from(std::env::var_os("RMI_MOTUBRAIN_BUNDLE").unwrap());
        let fixture = PathBuf::from(std::env::var_os("RMI_MOTUBRAIN_OBSERVATION_FIXTURE").unwrap());
        let profile: serde_json::Value = serde_json::from_str(
            &super::super::read_metadata(&bundle, "astribot_s1_profile.json").unwrap(),
        )
        .unwrap();
        let views: Vec<View> = serde_json::from_value(profile["views"].clone()).unwrap();
        for (i, view) in views.iter().enumerate() {
            view.validate().unwrap();
            let image = image::open(
                fixture
                    .join("observation")
                    .join(format!("{}.png", view.source)),
            )
            .unwrap()
            .into_rgb8();
            let (_, actual) = view.prepare(image).unwrap();
            let expected = image::open(fixture.join("da3-rust-fixture").join(format!("{i}.png")))
                .unwrap()
                .into_rgb8();
            assert_eq!(actual.dimensions(), expected.dimensions());
            let errors: Vec<u8> = actual
                .as_raw()
                .iter()
                .zip(expected.as_raw())
                .map(|(a, b)| a.abs_diff(*b))
                .collect();
            let max = errors.iter().copied().max().unwrap();
            let rmse = (errors.iter().map(|&d| f64::from(d).powi(2)).sum::<f64>()
                / errors.len() as f64)
                .sqrt();
            eprintln!(
                "{}: {}×{}, max_abs={max}, rmse={rmse:.9}",
                view.source,
                actual.width(),
                actual.height()
            );
            assert!(max <= 1 && rmse <= 0.25);
        }
    }
}
