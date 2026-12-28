//! DA3 patch inputs and interpolation of the learned DINO position grid.

use super::super::camera::{cubic_axis, weighted_sum};

pub(super) const PATCH: usize = 14;
pub(super) const POSITION_GRID: usize = 37;
pub(super) const PATCH_VALUES: usize = 3 * PATCH * PATCH;

/// DA3 resizes the prepared view in float using half-pixel bilinear sampling,
/// then applies ImageNet normalization. The patch projection expects each
/// patch in channel/y/x order, as in the checkpoint's Conv2d weights.
pub(super) fn image_patches(rgb: &[u8], input: [usize; 2], size: [usize; 2]) -> Vec<f32> {
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];
    let [height, width] = size;
    let [source_h, source_w] = input;
    let ys = bilinear_axis(source_h, height);
    let xs = bilinear_axis(source_w, width);
    let rgb: Vec<f32> = rgb
        .iter()
        .map(|&p| f32::from(p) / 255.0 * 2.0 - 1.0)
        .collect();
    let mut patches = Vec::with_capacity(height * width * 3);
    let pixel = |y, x, c| rgb[(y * source_w + x) * 3 + c];
    for patch_y in ys.chunks_exact(PATCH) {
        for patch_x in xs.chunks_exact(PATCH) {
            for ch in 0..3 {
                for &(y0, y1, ty) in patch_y {
                    for &(x0, x1, tx) in patch_x {
                        let top = (1.0 - tx) * pixel(y0, x0, ch) + tx * pixel(y0, x1, ch);
                        let bottom = (1.0 - tx) * pixel(y1, x0, ch) + tx * pixel(y1, x1, ch);
                        let value = (1.0 - ty) * top + ty * bottom;
                        patches.push(((value + 1.0) * 0.5 - MEAN[ch]) / STD[ch]);
                    }
                }
            }
        }
    }
    patches
}

fn bilinear_axis(input: usize, output: usize) -> Vec<(usize, usize, f32)> {
    let scale = input as f32 / output as f32;
    (0..output)
        .map(|i| {
            let source = (scale * (i as f32 + 0.5) - 0.5).max(0.0);
            let low = (source as usize).min(input - 1);
            (low, (low + 1).min(input - 1), source - low as f32)
        })
        .collect()
}

pub(super) fn position_table(source: &[f32], grid: [usize; 2], width: usize) -> Vec<f32> {
    if grid == [POSITION_GRID; 2] {
        return source.to_vec();
    }
    let [height, columns] = grid;
    // DINO passes an explicit scale with the historical +0.1 patch offset.
    let axis = |out: usize| {
        let scale = (POSITION_GRID as f64 / (out as f64 + 0.1)) as f32;
        cubic_axis(POSITION_GRID, out, scale)
    };
    let xs = axis(columns);
    let ys = axis(height);
    let mut output = vec![0.0; (1 + height * columns) * width];
    output[..width].copy_from_slice(&source[..width]);
    for (y, (y_indices, y_weights)) in ys.iter().enumerate() {
        for (x, (x_indices, x_weights)) in xs.iter().enumerate() {
            let offset = (1 + y * columns + x) * width;
            for (channel, value) in output[offset..offset + width].iter_mut().enumerate() {
                let horizontal = y_indices.map(|row| {
                    let start = (1 + row * POSITION_GRID) * width + channel;
                    weighted_sum(x_indices.map(|col| source[start + col * width]), *x_weights)
                });
                *value = weighted_sum(horizontal, *y_weights);
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_preprocessing_matches_torch_half_pixel_resize_and_chw_patch_order() {
        let image = [
            0, 230, 40, 80, 20, 40, 160, 90, 41, 200, 130, 70, 225, 190, 90, 255, 1, 110,
        ];
        let patches = image_patches(&image, [2, 3], [14, 28]);
        assert_eq!(patches.len(), 1176);
        // PyTorch F.interpolate(float RGB, mode="bilinear", align_corners=False)
        // followed by the pinned DA3Encoder ImageNet transform.
        for (index, expected) in [
            (0, -2.117904),
            (13, -0.8213154),
            (78, -0.68720055),
            (700, 1.0663394),
            (783, 2.2489083),
            (888, -0.9358993),
            (429, -1.1072767),
            (1153, -0.030401416),
        ] {
            assert!(
                (patches[index] - expected).abs() < 1e-6,
                "patch value {index}"
            );
        }
    }

    #[test]
    fn rectangular_positions_keep_class_token_and_use_dino_bicubic_offset() {
        let mut original = vec![9.0, -9.0];
        for i in 0..37 * 37 {
            original.extend([
                (i / 37 * 2 + i % 37 * 3) as f32,
                ((i % 83) as f32 - 35.0) * 0.1,
            ]);
        }
        let resized = position_table(&original, [3, 2], 2);
        assert_eq!(&resized[..2], &[9.0, -9.0]);
        assert_eq!(resized.len(), 14);
        // PyTorch bicubic with scale_factor=[3.1/37,2.1/37], no antialiasing.
        let expected = [
            36.00225, 0.8953981, 88.65201, 3.6865437, 59.903732, 0.46299484, 112.55347, 2.2179863,
            83.80037, -2.800122, 136.4501, -0.5728629,
        ];
        for (actual, expected) in resized[2..].iter().zip(expected) {
            assert!((actual - expected).abs() < 4e-5, "{actual} vs {expected}");
        }
    }
}
