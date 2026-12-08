//! The resampling the released Iris pipeline performs on the input images.
//!
//! The upstream pipeline resizes a character reference with `Image.BICUBIC`
//! and fits the first frame with `ImageOps.fit`, so the same pixels have to
//! come out here. The bicubic filter of Pillow is not the one the `image`
//! crate calls `CatmullRom`: Pillow uses the Keys kernel with `a = -0.5`,
//! turns the taps into 22-bit fixed point and rounds the result back to
//! eight bits after every pass. The steps below follow
//! `src/libImaging/Resample.c` of Pillow 13.0.0, so the two sides agree
//! pixel by pixel.

use image::{Rgb, RgbImage};

/// The fixed point precision Pillow keeps for an eight bit result.
const PRECISION_BITS: i32 = 32 - 8 - 2;
/// One unit of that fixed point.
const ONE: f64 = (1i64 << PRECISION_BITS) as f64;
/// The rounding offset the accumulator starts from.
const HALF: i64 = 1i64 << (PRECISION_BITS - 1);

/// The Keys bicubic kernel with `a = -0.5`.
fn bicubic_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// The filter window and the fixed point taps of every output pixel.
struct Coefficients {
    /// The first source index and the number of taps of every output pixel.
    bounds: Vec<(i32, usize)>,
    /// The taps of every output pixel, in 22-bit fixed point.
    taps: Vec<Vec<i32>>,
}

impl Coefficients {
    /// Build the coefficients of one pass, the way `precompute_coeffs` does.
    ///
    /// The window is centred on the output pixel and reaches `support` source
    /// pixels to both sides; the taps are normalized so that they sum to one.
    fn new(in_size: i32, in0: f64, in1: f64, out_size: i32) -> Self {
        let scale = (in1 - in0) / out_size as f64;
        let filterscale = if scale < 1.0 { 1.0 } else { scale };
        let support = 2.0 * filterscale;
        let inv_filterscale = 1.0 / filterscale;
        let mut bounds = Vec::with_capacity(out_size as usize);
        let mut taps = Vec::with_capacity(out_size as usize);
        for xx in 0..out_size {
            let center = in0 + (xx as f64 + 0.5) * scale;
            // The cast truncates towards zero, the way the C code does.
            let mut xmin = (center - support + 0.5) as i32;
            if xmin < 0 {
                xmin = 0;
            }
            let mut xmax = (center + support + 0.5) as i32;
            if xmax > in_size {
                xmax = in_size;
            }
            let count = (xmax - xmin) as usize;
            let mut weights = Vec::with_capacity(count);
            let mut total = 0.0f64;
            for x in 0..count {
                let weight =
                    bicubic_filter(((x as i32 + xmin) as f64 - center + 0.5) * inv_filterscale);
                weights.push(weight);
                total += weight;
            }
            if total != 0.0 {
                for weight in weights.iter_mut() {
                    *weight /= total;
                }
            }
            // `normalize_coeffs_8bpc` rounds half away from zero.
            let fixed = weights
                .iter()
                .map(|&weight| {
                    if weight < 0.0 {
                        (-0.5 + weight * ONE) as i32
                    } else {
                        (0.5 + weight * ONE) as i32
                    }
                })
                .collect();
            bounds.push((xmin, count));
            taps.push(fixed);
        }
        Coefficients { bounds, taps }
    }
}

/// The eight bit clip of a fixed point accumulator.
fn clip8(value: i64) -> u8 {
    value
        .checked_shr(PRECISION_BITS as u32)
        .unwrap_or(0)
        .clamp(0, 255) as u8
}

/// Resample every row of the image.
fn horizontal_pass(src: &RgbImage, out_width: u32, in0: f64, in1: f64) -> RgbImage {
    let (width, height) = src.dimensions();
    let coefficients = Coefficients::new(width as i32, in0, in1, out_width as i32);
    let mut out = RgbImage::new(out_width, height);
    for xx in 0..out_width as usize {
        let (xmin, count) = coefficients.bounds[xx];
        let taps = &coefficients.taps[xx];
        for y in 0..height {
            let mut accumulator = [HALF; 3];
            for (tap, &weight) in taps.iter().enumerate() {
                let pixel = src.get_pixel(xmin as u32 + tap as u32, y).0;
                for channel in 0..3 {
                    accumulator[channel] += pixel[channel] as i64 * weight as i64;
                }
            }
            out.put_pixel(
                xx as u32,
                y,
                Rgb([
                    clip8(accumulator[0]),
                    clip8(accumulator[1]),
                    clip8(accumulator[2]),
                ]),
            );
        }
    }
    out
}

/// Resample every column of the image.
fn vertical_pass(src: &RgbImage, out_height: u32, in0: f64, in1: f64) -> RgbImage {
    let (width, height) = src.dimensions();
    let coefficients = Coefficients::new(height as i32, in0, in1, out_height as i32);
    let mut out = RgbImage::new(width, out_height);
    for yy in 0..out_height as usize {
        let (ymin, count) = coefficients.bounds[yy];
        let taps = &coefficients.taps[yy];
        for x in 0..width {
            let mut accumulator = [HALF; 3];
            for (tap, &weight) in taps.iter().enumerate() {
                let pixel = src.get_pixel(x, ymin as u32 + tap as u32).0;
                for channel in 0..3 {
                    accumulator[channel] += pixel[channel] as i64 * weight as i64;
                }
            }
            out.put_pixel(
                x,
                yy as u32,
                Rgb([
                    clip8(accumulator[0]),
                    clip8(accumulator[1]),
                    clip8(accumulator[2]),
                ]),
            );
        }
    }
    out
}

/// Resample the image into the given size, sampling the given source box.
///
/// This is `Image.resize` of Pillow with the bicubic filter.
fn resize_box(src: &RgbImage, out_width: u32, out_height: u32, box_in: [f64; 4]) -> RgbImage {
    let (width, height) = src.dimensions();
    // Pillow copies the image when nothing has to be sampled.
    if out_width == width
        && out_height == height
        && box_in == [0.0, 0.0, width as f64, height as f64]
    {
        return src.clone();
    }
    let need_horizontal = out_width != width || box_in[0] != 0.0 || box_in[2] != out_width as f64;
    let need_vertical = out_height != height || box_in[1] != 0.0 || box_in[3] != out_height as f64;
    // Pillow runs the vertical pass first when the height shrinks much more
    // than the width.
    let horizontal_first = !((height as i64 - out_height as i64) > 0
        && (height as i64 - out_height as i64) > (width as i64 - out_width as i64) * 2);
    let mut current = src.clone();
    if horizontal_first {
        if need_horizontal {
            current = horizontal_pass(&current, out_width, box_in[0], box_in[2]);
        }
        if need_vertical {
            current = vertical_pass(&current, out_height, box_in[1], box_in[3]);
        }
    } else {
        if need_vertical {
            current = vertical_pass(&current, out_height, box_in[1], box_in[3]);
        }
        if need_horizontal {
            current = horizontal_pass(&current, out_width, box_in[0], box_in[2]);
        }
    }
    current
}

/// Resize the image into the given size, the way `Image.resize` does.
///
/// This is the bicubic resize the released pipeline applies to a character
/// reference before the encoder sees it.
pub fn resize(src: &RgbImage, out_width: u32, out_height: u32) -> RgbImage {
    let (width, height) = src.dimensions();
    resize_box(
        src,
        out_width,
        out_height,
        [0.0, 0.0, width as f64, height as f64],
    )
}

/// Scale the image to cover the given size and crop the overflow away.
///
/// This is `ImageOps.fit` of Pillow with the bicubic filter and a centered
/// crop, the way the released pipeline fits the first frame onto the canvas.
pub fn fit(src: &RgbImage, out_width: u32, out_height: u32) -> RgbImage {
    let (width, height) = src.dimensions();
    if width == 0 || height == 0 || out_width == 0 || out_height == 0 {
        return RgbImage::new(out_width.max(1), out_height.max(1));
    }
    let live_ratio = width as f64 / height as f64;
    let output_ratio = out_width as f64 / out_height as f64;
    let (crop_width, crop_height) = if live_ratio == output_ratio {
        (width as f64, height as f64)
    } else if live_ratio >= output_ratio {
        (output_ratio * height as f64, height as f64)
    } else {
        (width as f64, width as f64 / output_ratio)
    };
    let left = (width as f64 - crop_width) * 0.5;
    let top = (height as f64 - crop_height) * 0.5;
    resize_box(
        src,
        out_width,
        out_height,
        [left, top, left + crop_width, top + crop_height],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: u32, height: u32) -> RgbImage {
        let mut image = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                image.put_pixel(
                    x,
                    y,
                    Rgb([
                        (x * 31 + y * 7) as u8,
                        (x * 13 + y * 17) as u8,
                        (x * 5 + y * 29) as u8,
                    ]),
                );
            }
        }
        image
    }

    /// The pixels Pillow produces for the same image and size.
    ///
    /// `Pillow 13.0.0`, `Image.open(...).convert("RGB").resize((16, 12),
    /// Image.BICUBIC)` of a 8x6 gradient with the values above.
    const PILLOW_RESIZE: [u8; 576] = [
        0, 0, 0, 4, 0, 0, 21, 7, 1, 38, 14, 3, 53, 21, 6, 69, 27, 8, 84, 34, 11, 100, 40, 13, 115,
        47, 16, 131, 53, 18, 146, 60, 21, 162, 66, 23, 177, 73, 26, 194, 80, 28, 211, 87, 31, 219,
        90, 32, 1, 3, 5, 6, 5, 6, 23, 12, 9, 40, 19, 11, 55, 26, 14, 71, 32, 16, 86, 39, 19, 102,
        45, 21, 117, 52, 24, 133, 58, 26, 148, 65, 29, 164, 71, 31, 179, 78, 34, 196, 85, 36, 213,
        92, 39, 221, 95, 40, 3, 11, 21, 10, 14, 22, 27, 21, 25, 44, 28, 27, 59, 35, 30, 75, 41, 32,
        90, 48, 35, 106, 54, 37, 121, 61, 40, 137, 67, 42, 152, 74, 45, 168, 80, 47, 183, 87, 50,
        200, 94, 52, 217, 101, 55, 225, 104, 56, 6, 20, 36, 14, 23, 37, 31, 30, 40, 48, 37, 42, 63,
        44, 45, 79, 50, 47, 94, 57, 50, 110, 63, 52, 125, 70, 55, 141, 76, 57, 156, 83, 60, 172,
        89, 62, 187, 96, 65, 204, 103, 67, 221, 110, 70, 229, 113, 71, 9, 29, 51, 17, 32, 52, 34,
        39, 55, 51, 46, 57, 66, 53, 60, 82, 59, 62, 97, 66, 65, 113, 72, 67, 128, 79, 70, 144, 85,
        72, 159, 92, 75, 175, 98, 77, 190, 105, 80, 207, 112, 82, 224, 119, 85, 232, 122, 86, 13,
        37, 65, 21, 40, 66, 38, 47, 69, 55, 54, 71, 70, 61, 74, 86, 67, 76, 101, 74, 79, 117, 80,
        81, 132, 87, 84, 148, 93, 86, 163, 100, 89, 179, 106, 91, 194, 113, 94, 211, 120, 96, 228,
        127, 99, 236, 130, 100, 16, 46, 80, 24, 49, 81, 41, 56, 84, 58, 63, 86, 73, 70, 89, 89, 76,
        91, 104, 83, 94, 120, 89, 96, 135, 96, 99, 151, 102, 101, 166, 109, 104, 182, 115, 106,
        197, 122, 109, 214, 129, 111, 231, 136, 114, 239, 139, 115, 20, 54, 94, 28, 57, 95, 45, 64,
        98, 62, 71, 100, 77, 78, 103, 93, 84, 105, 108, 91, 108, 124, 97, 110, 139, 104, 113, 155,
        110, 115, 170, 117, 118, 186, 123, 120, 201, 130, 123, 218, 137, 125, 235, 144, 128, 243,
        147, 129, 23, 63, 109, 31, 66, 110, 48, 73, 113, 65, 80, 115, 80, 87, 118, 96, 93, 120,
        111, 100, 123, 127, 106, 125, 142, 113, 128, 158, 119, 130, 173, 126, 133, 189, 132, 135,
        204, 139, 138, 221, 146, 140, 238, 153, 143, 246, 156, 144, 27, 72, 124, 35, 75, 125, 52,
        82, 128, 69, 89, 130, 84, 96, 133, 100, 102, 135, 115, 109, 138, 131, 115, 140, 146, 122,
        143, 162, 128, 145, 177, 135, 148, 193, 141, 150, 208, 148, 153, 225, 155, 155, 242, 162,
        158, 250, 165, 159, 31, 81, 140, 39, 84, 141, 56, 91, 144, 73, 98, 146, 88, 105, 149, 104,
        111, 151, 119, 118, 154, 135, 124, 156, 150, 131, 159, 166, 137, 161, 181, 144, 164, 197,
        150, 166, 212, 157, 169, 229, 164, 171, 246, 171, 174, 254, 174, 175, 33, 86, 148, 41, 89,
        149, 58, 96, 152, 75, 103, 154, 90, 110, 157, 106, 116, 159, 121, 123, 162, 137, 129, 164,
        152, 136, 167, 168, 142, 169, 183, 149, 172, 199, 155, 174, 214, 162, 177, 231, 169, 179,
        248, 176, 182, 255, 179, 183,
    ];

    /// The pixels Pillow produces for the same image and size.
    ///
    /// `Pillow 13.0.0`, `ImageOps.fit(image, (12, 16), method=Image.BICUBIC)`
    /// of the same gradient.
    const PILLOW_FIT: [u8; 576] = [
        44, 17, 4, 55, 22, 6, 67, 26, 8, 78, 31, 10, 90, 36, 12, 102, 41, 14, 113, 46, 15, 125, 51,
        17, 137, 56, 19, 148, 61, 21, 160, 65, 23, 171, 70, 25, 45, 20, 8, 56, 25, 10, 68, 29, 12,
        79, 34, 14, 91, 39, 16, 103, 44, 18, 114, 49, 19, 126, 54, 21, 138, 59, 23, 149, 64, 25,
        161, 68, 27, 172, 73, 29, 47, 25, 17, 58, 30, 19, 70, 34, 21, 81, 39, 23, 93, 44, 25, 105,
        49, 27, 116, 54, 28, 128, 59, 30, 140, 64, 32, 151, 69, 34, 163, 73, 36, 174, 78, 38, 51,
        32, 30, 62, 37, 32, 74, 41, 34, 85, 46, 36, 97, 51, 38, 109, 56, 40, 120, 61, 41, 132, 66,
        43, 144, 71, 45, 155, 76, 47, 167, 80, 49, 178, 85, 51, 53, 39, 41, 64, 44, 43, 76, 48, 45,
        87, 53, 47, 99, 58, 49, 111, 63, 51, 122, 68, 52, 134, 73, 54, 146, 78, 56, 157, 83, 58,
        169, 87, 60, 180, 92, 62, 56, 46, 52, 67, 51, 54, 79, 55, 56, 90, 60, 58, 102, 65, 60, 114,
        70, 62, 125, 75, 63, 137, 80, 65, 149, 85, 67, 160, 90, 69, 172, 94, 71, 183, 99, 73, 59,
        52, 63, 70, 57, 65, 82, 61, 67, 93, 66, 69, 105, 71, 71, 117, 76, 73, 128, 81, 74, 140, 86,
        76, 152, 91, 78, 163, 96, 80, 175, 100, 82, 186, 105, 84, 61, 58, 74, 72, 63, 76, 84, 67,
        78, 95, 72, 80, 107, 77, 82, 119, 82, 84, 130, 87, 85, 142, 92, 87, 154, 97, 89, 165, 102,
        91, 177, 106, 93, 188, 111, 95, 64, 65, 85, 75, 70, 87, 87, 74, 89, 98, 79, 91, 110, 84,
        93, 122, 89, 95, 133, 94, 96, 145, 99, 98, 157, 104, 100, 168, 109, 102, 180, 113, 104,
        191, 118, 106, 66, 71, 96, 77, 76, 98, 89, 80, 100, 100, 85, 102, 112, 90, 104, 124, 95,
        106, 135, 100, 107, 147, 105, 109, 159, 110, 111, 170, 115, 113, 182, 119, 115, 193, 124,
        117, 69, 77, 107, 80, 82, 109, 92, 86, 111, 103, 91, 113, 115, 96, 115, 127, 101, 117, 138,
        106, 118, 150, 111, 120, 162, 116, 122, 173, 121, 124, 185, 125, 126, 196, 130, 128, 72,
        84, 118, 83, 89, 120, 95, 93, 122, 106, 98, 124, 118, 103, 126, 130, 108, 128, 141, 113,
        129, 153, 118, 131, 165, 123, 133, 176, 128, 135, 188, 132, 137, 199, 137, 139, 74, 91,
        129, 85, 96, 131, 97, 100, 133, 108, 105, 135, 120, 110, 137, 132, 115, 139, 143, 120, 140,
        155, 125, 142, 167, 130, 144, 178, 135, 146, 190, 139, 148, 201, 144, 150, 78, 98, 142, 89,
        103, 144, 101, 107, 146, 112, 112, 148, 124, 117, 150, 136, 122, 152, 147, 127, 153, 159,
        132, 155, 171, 137, 157, 182, 142, 159, 194, 146, 161, 205, 151, 163, 80, 103, 151, 91,
        108, 153, 103, 112, 155, 114, 117, 157, 126, 122, 159, 138, 127, 161, 149, 132, 162, 161,
        137, 164, 173, 142, 166, 184, 147, 168, 196, 151, 170, 207, 156, 172, 81, 106, 155, 92,
        111, 157, 104, 115, 159, 115, 120, 161, 127, 125, 163, 139, 130, 165, 150, 135, 166, 162,
        140, 168, 174, 145, 170, 185, 150, 172, 197, 154, 174, 208, 159, 176,
    ];

    #[test]
    fn the_resize_matches_pillow_pixel_by_pixel() {
        let resized = resize(&gradient(8, 6), 16, 12);
        let actual: Vec<u8> = resized.into_raw().into_iter().collect();
        assert_eq!(actual, PILLOW_RESIZE.to_vec());
    }

    #[test]
    fn the_fit_matches_pillow_pixel_by_pixel() {
        let fitted = fit(&gradient(8, 6), 12, 16);
        let actual: Vec<u8> = fitted.into_raw().into_iter().collect();
        assert_eq!(actual, PILLOW_FIT.to_vec());
    }

    #[test]
    fn an_image_of_the_target_size_is_copied_unchanged() {
        let image = gradient(8, 6);
        let resized = resize(&image, 8, 6);
        assert_eq!(resized.as_raw(), image.as_raw());
    }
}
