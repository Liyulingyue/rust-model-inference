//! H3 packs text, ordered references, target stereo and target video into a
//! single self-attention sequence. The two schedulers update only the tail.
use super::{Grid, Kind};
use crate::core::rng::TorchMt19937;

pub(super) struct Condition {
    pub kind: Kind,
    pub video: Option<(Vec<f32>, Grid)>,
    pub audio: Vec<f32>,
}

pub(super) struct Sequence {
    pub tags: Vec<usize>,
    pub positions: Vec<[f32; 3]>,
    pub video_indices: Vec<usize>,
    pub audio_indices: Vec<usize>,
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    pub target_audio: usize,
    pub target_video: usize,
    pub grid: Grid,
}

fn spatial(dim: usize, i: usize, area: usize) -> f32 {
    let sqrt = (area as f64).sqrt();
    let left = (1. - dim as f64 / sqrt) * 0.5;
    ((left + (i * 2) as f64 / sqrt) * 32.) as f32
}

fn span(i: usize) -> f64 {
    if i.is_multiple_of(5) {
        5. / 3.
    } else {
        20. / 3.
    }
}

fn normal(rng: &mut TorchMt19937, n: usize) -> Vec<f32> {
    let mut x = vec![0.; n];
    rng.fill_normal_torch_cpu(&mut x);
    x
}

fn noise_video(rng: &mut TorchMt19937, shape: Grid) -> Vec<f32> {
    let x = normal(rng, shape.len() * 24);
    let mut out = vec![0.; x.len()];
    for (i, row) in out.as_chunks_mut::<24>().0.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = x[c * shape.len() + i];
        }
    }
    out
}

fn patch_indices(shape: Grid) -> impl Iterator<Item = usize> {
    (0..shape.len() * 24).map(move |i| {
        let patch = i / 96;
        let (t, y, x) = (
            patch / (shape.h * shape.w / 4),
            patch / (shape.w / 2) % (shape.h / 2),
            patch % (shape.w / 2),
        );
        shape.index(t, 2 * y + i / 2 % 2, 2 * x + i % 2) * 24 + i / 4 % 24
    })
}

impl Sequence {
    pub fn new(
        tags: Vec<usize>,
        grid: Grid,
        audio_frames: usize,
        conditions: Vec<Condition>,
        seed: u64,
        aug: f32,
    ) -> Self {
        let text_rows = tags.len();
        let mut s = Self {
            positions: (0..text_rows).map(|i| [i as f32, 0., 0.]).collect(),
            tags,
            grid,
            video_indices: Vec::new(),
            audio_indices: Vec::new(),
            video: Vec::new(),
            audio: Vec::new(),
            target_audio: 0,
            target_video: 0,
        };
        let mut time = text_rows as f64;
        let mut rng = TorchMt19937::new(seed);
        for cond in conditions {
            let canvas = cond.video.as_ref().map_or(grid, |(_, shape)| *shape);
            let audio_length = cond.audio.len() / 64;
            s.push_audio(cond.audio, canvas, time);
            if let Some((mut z, shape)) = cond.video {
                let origin = if cond.kind == Kind::Last {
                    time + (0..grid.t).map(span).sum::<f64>() - span(0)
                } else {
                    time
                };
                // The pinned Diffusers scheduler casts the timestep to the sample dtype before subtraction.
                let noise = noise_video(&mut rng, shape);
                for (v, n) in z.iter_mut().zip(noise) {
                    *v = aug * *v + (1. - aug) * n;
                }
                s.push_video(&z, shape, origin);
            }
            time += match cond.kind {
                Kind::First | Kind::Last => 0.,
                Kind::Image => 1.,
                Kind::Audio => audio_length as f64,
                Kind::Video => (audio_length as f64).max((0..canvas.t).map(span).sum()),
            };
        }
        s.target_video = grid.len() / 4;
        s.target_audio = audio_frames * 2;
        // The release draws target *video* before stereo audio but places
        // audio first in the packed sequence.
        let video = noise_video(&mut rng, grid);
        s.push_audio(normal(&mut rng, audio_frames * 64), grid, time);
        s.push_video(&video, grid, time);
        s
    }

    fn push_audio(&mut self, z: Vec<f32>, shape: Grid, origin: f64) {
        let n = z.len() / 64;
        for channel in 0..2 {
            let w = spatial(shape.w, channel * (shape.w / 2 - 1), shape.w * shape.h);
            for i in 0..n {
                self.audio_indices.push(self.tags.len());
                self.tags.push(2);
                self.positions.push([(origin + i as f64) as f32, 0., w]);
            }
        }
        self.audio.extend(z);
    }

    fn push_video(&mut self, z: &[f32], shape: Grid, mut origin: f64) {
        let area = shape.h * shape.w;
        for t in 0..shape.t {
            for y in 0..shape.h / 2 {
                for x in 0..shape.w / 2 {
                    self.video_indices.push(self.tags.len());
                    self.tags.push(0);
                    self.positions.push([
                        origin as f32,
                        spatial(shape.h, y, area),
                        spatial(shape.w, x, area),
                    ]);
                }
            }
            origin += span(t);
        }
        self.video.extend(patch_indices(shape).map(|i| z[i]));
    }

    pub fn times(&self, video: f32, audio: f32, aug: f32) -> (Vec<f32>, Vec<usize>) {
        let mut rows = vec![video; self.tags.len()];
        for &i in &self.video_indices[..self.video_indices.len() - self.target_video] {
            rows[i] = video.max(aug);
        }
        for (j, &i) in self.audio_indices.iter().enumerate() {
            rows[i] = if j < self.audio_indices.len() - self.target_audio {
                1.
            } else {
                audio
            };
        }
        let mut values = Vec::with_capacity(4);
        for &t in &rows {
            if !values.contains(&t) {
                values.push(t);
            }
        }
        values.sort_by(f32::total_cmp);
        let indices = rows
            .iter()
            .map(|t| values.iter().position(|v| v == t).unwrap())
            .collect();
        (values, indices)
    }

    pub fn output(mut self) -> (Vec<f32>, Vec<f32>) {
        let mut video = vec![0.; self.grid.len() * 24];
        let target = &self.video[self.video.len() - video.len()..];
        for (index, &v) in patch_indices(self.grid).zip(target) {
            video[index] = v;
        }
        let audio = self
            .audio
            .split_off(self.audio.len() - self.target_audio * 32);
        (video, audio)
    }
}

pub(super) fn schedule(steps: usize, shift: f64) -> Vec<f32> {
    // Diffusers evaluates (shift - 1) as a Python scalar. Round the two
    // coefficients independently when they enter the FP32 tensor operations.
    let slope = (shift - 1.) as f32;
    let shift = shift as f32;
    let spacing = 1. / (steps - 1) as f32;
    (0..steps)
        .map(|i| {
            let base = if i < steps / 2 {
                // Match the single rounding in the leading half of the
                // reference CPU linspace before shifting the two clocks.
                (-spacing).mul_add(i as f32, 1.)
            } else {
                spacing * (steps - 1 - i) as f32
            };
            shift * base / (1. + slope * base)
        })
        .collect()
}

pub(super) fn step(z: &mut [f32], velocity: Vec<f32>, sigma: f32, next: f32) {
    let ratio = next / sigma;
    let sigma_t = 1. - (1. - sigma);
    let offset = z.len() - velocity.len();
    for (x, v) in z[offset..].iter_mut().zip(velocity) {
        let denoised = *x + sigma_t * v;
        *x = ratio * *x + (1. - ratio) * denoised;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-5, "{a} is not close to {e}");
        }
    }

    #[test]
    fn rectangular_packing_keeps_channels_then_spatial_offsets() {
        let shape = Grid { t: 2, h: 4, w: 6 };
        let indices: Vec<_> = patch_indices(shape).collect();
        assert_eq!(&indices[..8], &[0, 24, 144, 168, 1, 25, 145, 169]);
        assert_eq!(indices[96], 48);
        assert_eq!(indices[576], 576);
        let mut sorted = indices;
        sorted.sort_unstable();
        assert!(sorted.iter().copied().eq(0..shape.len() * 24));
    }

    #[test]
    fn two_clocks_preserve_reference_order_and_freeze_conditioning() {
        let shape = Grid { t: 7, h: 2, w: 4 };
        let refs = vec![
            Condition {
                kind: Kind::Audio,
                video: None,
                audio: vec![0.5; 128],
            },
            Condition {
                kind: Kind::Video,
                video: Some((vec![1.; shape.len() * 24], shape)),
                audio: vec![0.25; 64],
            },
        ];
        let mut s = Sequence::new(vec![1, 0, 1], shape, 37, refs, 42, 0.999);
        close(&[s.positions[3][0]], &[3.]);
        close(&[s.positions[7][0]], &[5.]);
        close(&[s.positions[9][0]], &[5.]);
        assert_eq!(s.video_indices[0], 9);
        assert_eq!(s.audio_indices[6], 23);
        close(&[s.positions[23][0]], &[(5. + 22. * 5. / 3.) as f32]);
        let (times, rows) = s.times(0.25, 0.75, 0.999);
        close(&times, &[0.25, 0.75, 0.999, 1.]);
        assert_eq!(&rows[..10], &[0, 0, 0, 3, 3, 3, 3, 3, 3, 2]);
        assert_eq!(rows[23], 1);
        let old = s.audio.clone();
        step(&mut s.audio, vec![1.; s.target_audio * 32], 1., 0.5);
        assert_eq!(&s.audio[..192], &old[..192]);
        assert!((s.audio[192] - old[192] - 0.5).abs() < 1e-6);
        let (v, a) = s.output();
        assert_eq!((v.len(), a.len()), (shape.len() * 24, 37 * 64));
    }

    #[test]
    fn shifted_clocks_match_diffusers_near_the_noisy_endpoint() {
        // The DiT consumes 1 - sigma. Near the noisy endpoint, a small
        // grid error is a much larger relative error in the input clock.
        // MiniMaxH3Scheduler(shift=...).set_timesteps(points), CPU FP32.
        for (points, shift, index, expected) in [
            (30, 3., 5, 0.064_934_97_f32),
            (40, 12., 13, 0.040_000_08),
            (100, 12., 9, 0.008_264_482),
            (199, 3., 23, 0.041_970_85),
            (12, 4.3, 1, 0.022_727_191),
            (31, 1.7, 1, 0.019_880_712),
        ] {
            let actual = 1. - schedule(points, shift)[index];
            assert!(
                (actual - expected).abs() <= 1e-6 * expected,
                "points={points} shift={shift} step={index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn keyframes_share_target_clock_and_dual_schedules_are_distinct() {
        let grid = Grid { t: 7, h: 2, w: 2 };
        let still = Grid { t: 1, ..grid };
        let refs = [Kind::First, Kind::Last].map(|kind| Condition {
            kind,
            video: Some((vec![0.; 96], still)),
            audio: vec![],
        });
        let s = Sequence::new(vec![1, 1], grid, 37, refs.into(), 123, 0.999);
        close(&[s.positions[2][0]], &[2.]);
        close(&[s.positions[3][0]], &[37.]);
        close(&[s.positions[4][0]], &[2.]);
        close(&[s.positions[78][0]], &[2.]);
        close(&s.times(0., 0., 0.999).0, &[0., 0.999]);
        close(&schedule(3, 12.), &[1., 12. / 13., 0.]);
        close(&schedule(3, 3.), &[1., 0.75, 0.]);
    }
}
