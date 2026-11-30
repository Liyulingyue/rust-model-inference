use super::TILE;
use image::RgbImage;

pub(super) fn positions(length: usize, tile: usize) -> Vec<usize> {
    let end = length.saturating_sub(tile);
    let mut starts: Vec<_> = (0..end).step_by(3 * tile / 4).collect();
    starts.push(end);
    starts
}

fn cubic(x: f32) -> f32 {
    let x = x.abs();
    const A: f32 = -0.75;
    if x <= 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    }
}

pub(super) fn tile(image: &RgbImage, top: usize, left: usize, factor: usize) -> Vec<f32> {
    let input = TILE / factor;
    let get = |y: usize, x: usize, c: usize| {
        let y = (top + y).min(image.height() as usize - 1) as u32;
        let x = (left + x).min(image.width() as usize - 1) as u32;
        f32::from(image[(x, y)][c]) / 255.0
    };
    let mut tile = vec![0.0; 3 * TILE * TILE];
    if factor == 1 {
        for (c, plane) in tile.chunks_exact_mut(TILE * TILE).enumerate() {
            for (i, value) in plane.iter_mut().enumerate() {
                *value = get(i / TILE, i % TILE, c);
            }
        }
        return tile;
    }
    let taps: Vec<_> = (0..TILE)
        .map(|i| {
            let center = (i as f32 + 0.5) / factor as f32 - 0.5;
            let base = center.floor() as isize;
            let frac = center - base as f32;
            std::array::from_fn::<_, 4, _>(|j| {
                let offset = j as isize - 1;
                (
                    (base + offset).clamp(0, input as isize - 1) as usize,
                    cubic(frac - offset as f32),
                )
            })
        })
        .collect();
    let mut horizontal = vec![0.0; input * TILE];
    for (c, plane) in tile.chunks_exact_mut(TILE * TILE).enumerate() {
        for (y, row) in horizontal.chunks_exact_mut(TILE).enumerate() {
            for (out, taps) in row.iter_mut().zip(&taps) {
                *out = taps.iter().map(|&(x, w)| get(y, x, c) * w).sum();
            }
        }
        for (row, taps) in plane.chunks_exact_mut(TILE).zip(&taps) {
            for (x, out) in row.iter_mut().enumerate() {
                let value: f32 = taps
                    .iter()
                    .map(|&(y, w)| horizontal[y * TILE + x] * w)
                    .sum();
                *out = value.clamp(0.0, 1.0);
            }
        }
    }
    tile
}

pub(super) fn hann(first: bool, last: bool) -> Vec<f32> {
    (0..TILE)
        .map(|i| {
            if (first && i < TILE / 2) || (last && i >= TILE / 2) {
                1.0
            } else {
                0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / TILE as f32).cos()
            }
        })
        .collect()
}

pub(super) struct Blend {
    width: usize,
    height: usize,
    sums: Vec<f32>,
    weights: Vec<f32>,
}

impl Blend {
    pub(super) fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            sums: vec![0.0; width * height * 3],
            weights: vec![0.0; width * height],
        }
    }

    pub(super) fn add(&mut self, pixels: &[f32], top: usize, left: usize, wy: &[f32], wx: &[f32]) {
        for (y, wy) in wy.iter().take(self.height - top).enumerate() {
            for (x, wx) in wx.iter().take(self.width - left).enumerate() {
                let weight = wy * wx;
                let i = (top + y) * self.width + left + x;
                self.weights[i] += weight;
                for c in 0..3 {
                    let value = pixels[(c * TILE + y) * TILE + x];
                    // Diffusers clamps the VAE's [-1, 1] output before overlap blending.
                    self.sums[i * 3 + c] += (value.clamp(-1.0, 1.0) + 1.0) * 0.5 * weight;
                }
            }
        }
    }

    pub(super) fn finish(self) -> Vec<u8> {
        let mut output = vec![0; self.sums.len()];
        for ((rgb, sums), w) in output
            .chunks_exact_mut(3)
            .zip(self.sums.chunks_exact(3))
            .zip(self.weights)
        {
            for (out, sum) in rgb.iter_mut().zip(sums) {
                *out = (sum / w.max(1e-6) * 255.0).clamp(0.0, 255.0) as u8;
            }
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn covers_the_last_tile_once_and_replicates_a_tiny_input() {
        assert_eq!(positions(1, 256), [0]);
        assert_eq!(positions(448, 256), [0, 192]);
        assert_eq!(positions(450, 256), [0, 192, 194]);
        let image = RgbImage::from_pixel(1, 1, image::Rgb([255, 127, 0]));
        let tiled = tile(&image, 0, 0, 4);
        for (plane, expected) in tiled
            .chunks_exact(TILE * TILE)
            .zip([1.0, 127.0 / 255.0, 0.0])
        {
            assert!(plane.iter().all(|pixel| (pixel - expected).abs() < 2e-6));
        }
        assert_eq!(hann(true, true), vec![1.0; TILE]);
    }

    #[test]
    fn blending_crops_and_truncates_after_normalizing_weights() {
        let mut blend = Blend::new(3, 2);
        blend.add(
            &vec![0.0; 3 * TILE * TILE],
            0,
            0,
            &hann(true, true),
            &hann(true, true),
        );
        assert_eq!(blend.finish(), [127; 18]);
    }
}
