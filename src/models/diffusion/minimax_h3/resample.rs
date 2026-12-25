//! RGB8 resampling for the two stages of H3 image conditioning.
//! The canvas uses Pillow Lanczos. The Qwen fast processor uses antialiased
//! Keys bicubic on bytes with signed 16-bit coefficients on each axis.

#[derive(Clone, Copy)]
pub(super) enum Filter {
    Lanczos,
    Cubic,
}

impl Filter {
    fn weight(self, distance: f64) -> f64 {
        let x = distance.abs();
        match self {
            Self::Cubic if x < 1. => 1. + x * x * (1.5 * x - 2.5),
            Self::Cubic if x < 2. => -0.5 * (x - 1.) * (x - 2.).powi(2),
            Self::Lanczos if x == 0. => 1.,
            Self::Lanczos if x < 3. => {
                let u = std::f64::consts::PI * x;
                (u.sin() / u) * ((u / 3.).sin() / (u / 3.))
            }
            _ => 0.,
        }
    }

    pub(super) fn resize(
        self,
        src: &[u8],
        (w, h): (usize, usize),
        (width, height): (usize, usize),
    ) -> Result<Vec<u8>, String> {
        if w.min(h).min(width).min(height) == 0
            || w.checked_mul(h).and_then(|n| n.checked_mul(3)) != Some(src.len())
            || width
                .checked_mul(h.max(height))
                .is_none_or(|n| n > 64 * 1024 * 1024)
        {
            return Err("invalid or oversized H3 RGB resize".into());
        }
        let horizontal = (w != width).then(|| Axis::new(self, w, width).apply(src, w, 3));
        if h == height {
            return Ok(horizontal.unwrap_or_else(|| src.to_vec()));
        }
        let rows = horizontal.as_deref().unwrap_or(src);
        Ok(Axis::new(self, h, height).apply(rows, h, width * 3))
    }
}

struct Axis {
    // Start in the input, range in the shared coefficient array.
    spans: Vec<(usize, std::ops::Range<usize>)>,
    weights: Vec<i32>,
    bits: u32,
}

impl Axis {
    fn new(filter: Filter, input: usize, output: usize) -> Self {
        let ratio = input as f64 / output as f64;
        let scale = ratio.max(1.);
        let radius = scale
            * match filter {
                Filter::Cubic => 2.,
                Filter::Lanczos => 3.,
            };
        let mut spans = Vec::with_capacity(output);
        let mut weights = Vec::new();
        for dst in 0..output {
            let center = (dst as f64 + 0.5) * ratio;
            let first = (center + 0.5 - radius) as usize;
            let end = ((center + 0.5 + radius) as usize).min(input);
            let start = weights.len();
            weights.extend((first..end).map(|i| filter.weight((i as f64 + 0.5 - center) / scale)));
            // Re-normalize clipped kernels at the edges.
            let total: f64 = weights[start..].iter().sum();
            for value in &mut weights[start..] {
                *value /= total;
            }
            spans.push((first, start..weights.len()));
        }
        // Pillow reserves two accumulator guard bits. The fast byte
        // processor also needs every scaled coefficient to fit in i16.
        let mut bits = 22;
        if matches!(filter, Filter::Cubic) {
            let peak = weights.iter().copied().fold(0., f64::max);
            while (peak * (1u32 << bits) as f64).round() > i16::MAX as f64 {
                bits -= 1;
            }
        }
        let weights = weights
            .into_iter()
            .map(|v| (v * (1u32 << bits) as f64).round() as i32)
            .collect();
        Self {
            spans,
            weights,
            bits,
        }
    }

    // A sample is an RGB triplet horizontally and an entire row vertically.
    // Keep the intermediate in RGB8. Combining the passes changes the way
    // high contrast edges are clipped before the next interpolation.
    fn apply(&self, src: &[u8], input: usize, stride: usize) -> Vec<u8> {
        let mut result = Vec::with_capacity(src.len() / input * self.spans.len());
        let mut sums = vec![0i64; stride];
        for line in src.chunks_exact(input * stride) {
            for (first, span) in &self.spans {
                sums.fill(1 << (self.bits - 1));
                let samples = line[first * stride..].chunks_exact(stride);
                for (&weight, bytes) in self.weights[span.clone()].iter().zip(samples) {
                    for (acc, &byte) in sums.iter_mut().zip(bytes) {
                        *acc += i64::from(byte) * i64::from(weight);
                    }
                }
                result.extend(sums.iter().map(|s| (s >> self.bits).clamp(0, 255) as u8));
            }
        }
        result
    }
}
