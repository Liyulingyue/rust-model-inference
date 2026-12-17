use super::{
    audio, conditioning,
    layout::{self, Condition, Sequence},
    trace, transformer, video,
    weights::{self, Graph},
    Frames, Grid, Kind, Reference, Variant,
};
use crate::{
    compute::ComputePolicy,
    core::{
        tensor::{GGMLType, MetaValue, TensorSource},
        thread_pool::ComputePool,
    },
};
use std::sync::Arc;
use tokenizers::Tokenizer;

const ANCHOR_TIME: f32 = 0.999;
const MULTIPLE: usize = 32;

#[derive(Clone, Debug)]
pub struct Options {
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub frames: usize,
    pub steps: usize,
    pub seed: u64,
    pub flow_shift: f32,
    pub audio_flow_shift: f32,
    pub reference_image_short_edge: usize,
    pub canvas_short_edge: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            frames: 124,
            steps: 30,
            seed: 42,
            flow_shift: 12.,
            audio_flow_shift: 3.,
            reference_image_short_edge: 2048,
            canvas_short_edge: 768,
        }
    }
}

fn aligned(n: f64) -> usize {
    ((n / MULTIPLE as f64).round_ties_even() as usize).max(1) * MULTIPLE
}

fn dimensions(w: usize, h: usize, short: usize, cap: bool) -> Result<(usize, usize), String> {
    if w.min(h) == 0 || w.max(h) as f64 / w.min(h) as f64 > 4. {
        return Err("H3 reference aspect ratio must be between 1:4 and 4:1".into());
    }
    let mut scale = short as f64 / w.min(h) as f64;
    if cap {
        scale = scale.min(((768. * 1344.) / (w as f64 * h as f64)).sqrt());
    }
    Ok((aligned(w as f64 * scale), aligned(h as f64 * scale)))
}

// Audio is trimmed at its native sample rate before resampling. Torchaudio
// rounds fractional output lengths up, so a second floor would discard a
// stereo pair for some frame counts and sample rates.
fn reference_samples(frames: usize) -> usize {
    (frames * 32_000).div_ceil(24)
}

impl Options {
    pub fn validate(&self) -> Result<(), String> {
        let valid_size = match (self.width, self.height) {
            (None, None) => true,
            (Some(w), Some(h)) => {
                w.min(h) > 0
                    && w.is_multiple_of(MULTIPLE)
                    && h.is_multiple_of(MULTIPLE)
                    && w.checked_mul(h).is_some_and(|n| n <= 2048 * 2048)
                    && w.max(h) <= 4 * w.min(h)
            }
            _ => false,
        };
        if !valid_size {
            return Err("H3 width and height must be supplied together, multiples of 32, at most 4 MP and within 1:4 to 4:1".into());
        }
        if !(22..=345).contains(&self.frames) {
            return Err("H3 frames must be in 22..=345 at 24 fps".into());
        }
        if !(2..=1000).contains(&self.steps) {
            return Err("H3 steps must be 2..=1000 (including terminal sigma)".into());
        }
        for shift in [self.flow_shift, self.audio_flow_shift] {
            if !shift.is_finite()
                || shift <= 0.
                || layout::schedule(self.steps, shift)
                    .windows(2)
                    .any(|v| v[0] <= v[1] || !v[0].is_finite())
            {
                return Err(
                    "H3 flow shifts must produce finite, strictly decreasing sigma grids".into(),
                );
            }
        }
        for d in [self.reference_image_short_edge, self.canvas_short_edge] {
            if !(32..=2048).contains(&d) || !d.is_multiple_of(32) {
                return Err("H3 short edges must be multiples of 32 in 32..=2048".into());
            }
        }
        Ok(())
    }

    pub fn aligned_frames(&self) -> usize {
        self.frames
            .saturating_sub(5)
            .div_ceil(17)
            .saturating_mul(17)
            .saturating_add(5)
    }

    pub fn validate_prompt(prompt: &str) -> Result<(), String> {
        if prompt.trim().is_empty()
            || prompt.len() > 65536
            || prompt.contains("<|image_pad|>")
            || prompt.contains("<|video_pad|>")
        {
            return Err(
                "expected a nonempty prompt of at most 65536 bytes without visual placeholders"
                    .into(),
            );
        }
        Ok(())
    }

    pub fn validate_input(
        &self,
        variant: Variant,
        prompt: &str,
        refs: &[Reference],
    ) -> Result<(), String> {
        self.validate()?;
        Self::validate_prompt(prompt)?;
        variant.validate_kinds(&refs.iter().map(|r| r.kind).collect::<Vec<_>>())?;
        // Trimming to the target happens during media decoding or normalize().
        // The soundtrack of a video belongs to that video, not the separate
        // allowance for uploaded audio files.
        let target = self.aligned_frames();
        let mut video_frames = 0;
        let mut audio_samples = 0;
        for (index, r) in refs.iter().enumerate() {
            if (r.kind == Kind::Audio) != r.frames.is_none()
                || (r.kind == Kind::Audio && r.pcm.is_empty())
                || (!matches!(r.kind, Kind::Video | Kind::Audio) && !r.pcm.is_empty())
                || !r.pcm.len().is_multiple_of(2)
                || r.pcm.iter().any(|v| !v.is_finite())
            {
                return Err(format!("incompatible media for H3 reference {index}"));
            }
            if r.kind == Kind::Audio {
                audio_samples += (r.pcm.len() / 2).min(reference_samples(target));
            }
            if let Some(frames) = &r.frames {
                let grid = frames.grid()?;
                if r.kind == Kind::Video {
                    video_frames += grid.t.min(target);
                    if grid.t < 13 {
                        return Err(
                            "H3 reference video requires at least 13 frames at 24 fps".into()
                        );
                    }
                    if !grid.h.is_multiple_of(32)
                        || !grid.w.is_multiple_of(32)
                        || grid.h * grid.w > 2048 * 2048
                    {
                        return Err("H3 reference videos must use the resolved video canvas".into());
                    }
                } else {
                    if grid.t != 1 {
                        return Err("H3 still image must be one frame".into());
                    }
                    dimensions(grid.w, grid.h, self.reference_image_short_edge, false)?;
                }
            }
        }
        if video_frames > 15 * 24 || audio_samples > 15 * 32_000 {
            return Err("Ref2VA accepts up to 15 seconds each of reference video and audio".into());
        }
        Ok(())
    }

    /// Resize the video to this size during decoding so the raw full-size
    /// clip never needs to be retained. Each video has its own aspect ratio.
    pub fn video_canvas(&self, width: usize, height: usize) -> Result<(usize, usize), String> {
        dimensions(width, height, self.canvas_short_edge, true)
    }

    fn canvas(&self, variant: Variant, refs: &[Reference]) -> Result<(usize, usize), String> {
        if let (Some(w), Some(h)) = (self.width, self.height) {
            return Ok((w, h));
        }
        if variant == Variant::Fl2va {
            if let Some(f) = refs.first().and_then(|r| r.frames.as_ref()) {
                return dimensions(f.width, f.height, self.canvas_short_edge, true);
            }
        }
        dimensions(16, 9, self.canvas_short_edge, true)
    }
}

impl Variant {
    pub fn validate_kinds(self, kinds: &[Kind]) -> Result<(), String> {
        let count = |k: Kind| kinds.iter().filter(|&&v| v == k).count();
        match self {
            Self::Fl2va => {
                if !matches!(
                    kinds,
                    [] | [Kind::First] | [Kind::Last] | [Kind::First, Kind::Last]
                ) {
                    return Err(
                        "FL2VA supports only first and/or last keyframes, in that order".into(),
                    );
                }
            }
            Self::Ref2va => {
                if count(Kind::Image) + count(Kind::Video) == 0
                    || count(Kind::First) + count(Kind::Last) > 0
                {
                    return Err(
                        "Ref2VA requires an image or video and accepts optional audio references"
                            .into(),
                    );
                }
                if kinds.len() > 12
                    || count(Kind::Image) > 9
                    || count(Kind::Video) > 3
                    || count(Kind::Audio) > 3
                {
                    return Err("Ref2VA limits are 9 images, 3 videos, 3 audio clips and 12 references total".into());
                }
            }
        }
        Ok(())
    }
}

pub(super) fn resize(
    frames: &mut Frames,
    width: usize,
    height: usize,
    cover: bool,
) -> Result<(), String> {
    let shape = frames.grid()?;
    if (shape.w, shape.h) == (width, height) {
        return Ok(());
    }
    let (w, h) = if cover {
        let scale = (width as f64 / shape.w as f64).max(height as f64 / shape.h as f64);
        (
            width.max((scale * shape.w as f64).round_ties_even() as usize),
            height.max((scale * shape.h as f64).round_ties_even() as usize),
        )
    } else {
        (width, height)
    };
    if w.checked_mul(h).is_none_or(|n| n > 64 * 1024 * 1024) {
        return Err("H3 resized reference exceeds 64 megapixels".into());
    }
    let mut rgb = Vec::with_capacity(width * height * 3);
    for frame in frames.rgb.chunks_exact(shape.h * shape.w * 3) {
        let img = image::RgbImage::from_raw(shape.w as u32, shape.h as u32, frame.to_vec())
            .ok_or("invalid reference size")?;
        // Pillow clips back to RGB8 between horizontal and vertical passes.
        // A single floating-point resize can overshoot at high-contrast edges.
        let scale = |im: &image::RgbImage, w, h| {
            image::imageops::resize(im, w, h, image::imageops::FilterType::Lanczos3)
        };
        let img = if w == shape.w {
            img
        } else {
            scale(&img, w as u32, shape.h as u32)
        };
        let resized = if h == shape.h {
            img
        } else {
            scale(&img, w as u32, h as u32)
        };
        for y in 0..height {
            let offset = (((h - height) / 2 + y) * w + (w - width) / 2) * 3;
            rgb.extend_from_slice(&resized.as_raw()[offset..offset + width * 3]);
        }
    }
    *frames = Frames { height, width, rgb };
    Ok(())
}

fn normalize(refs: &mut [Reference], canvas: (usize, usize), opts: &Options) -> Result<(), String> {
    let n = opts.aligned_frames();
    for (index, r) in refs.iter_mut().enumerate() {
        r.pcm.truncate(reference_samples(n) * 2);
        if let Some(frames) = &mut r.frames {
            let grid = frames.grid()?;
            if r.kind == Kind::Video {
                frames.rgb.truncate(n * grid.h * grid.w * 3);
                continue;
            }
            let (width, height) = match r.kind {
                Kind::Image => dimensions(grid.w, grid.h, opts.reference_image_short_edge, false)?,
                _ => canvas,
            };
            resize(frames, width, height, index > 0 && r.kind == Kind::Last)?;
        }
    }
    Ok(())
}

pub struct Output {
    pub video: Frames,
    /// Interleaved stereo samples at 32 kHz.
    pub pcm: Vec<f32>,
}

pub struct Engine {
    source: Arc<dyn TensorSource>,
    tokenizer: Tokenizer,
    variant: Variant,
    format: GGMLType,
    pool: Arc<ComputePool>,
}

impl Engine {
    pub fn load(source: Arc<dyn TensorSource>, threads: usize) -> Result<Self, String> {
        let (variant, format) = weights::metadata(source.as_ref())?;
        for (name, dims) in weights::schema(variant) {
            weights::check(source.as_ref(), &name, &dims, format)?;
        }
        let json = source
            .metadata("minimax_h3.tokenizer")
            .and_then(MetaValue::to_string_val)
            .ok_or("missing H3 tokenizer")?;
        let tokenizer = weights::tokenizer(json)?;
        let pool = Arc::new(ComputePool::new(threads.max(1)));
        Ok(Self {
            source,
            tokenizer,
            variant,
            format,
            pool,
        })
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    pub fn generate(
        &self,
        prompt: &str,
        mut refs: Vec<Reference>,
        options: &Options,
        policy: ComputePolicy,
    ) -> Result<Output, String> {
        options.validate_input(self.variant, prompt, &refs)?;
        let (width, height) = options.canvas(self.variant, &refs)?;
        normalize(&mut refs, (width, height), options)?;
        let frames = options.aligned_frames();
        let grid = Grid {
            t: (frames - 5) / 17 * 5 + 2,
            h: height / 16,
            w: width / 16,
        };
        let g = Graph::load(
            self.source.as_ref(),
            &weights::schema(self.variant),
            self.format,
            self.pool.clone(),
            policy,
        )?;
        let mut p = conditioning::present(&g, &self.tokenizer, &refs, prompt)?;
        #[cfg(feature = "parity-trace")]
        trace(
            "h3.ids",
            None,
            &p.ids.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        )?;
        let text = conditioning::encode(&g, &p, 50)?;
        trace("h3.text", None, &text)?;
        let tags = std::mem::take(&mut p.tags);
        drop(p);
        let mut conditions = Vec::new();
        for mut r in refs {
            if r.kind == Kind::Video {
                let f = r.frames.as_mut().ok_or("video frames missing")?;
                let count = ((f.grid()?.t - 5) / 17).max(1) * 17 + 5;
                f.rgb.truncate(count * f.width * f.height * 3);
            }
            let video = r
                .frames
                .as_ref()
                .map(|f| video::encode(&g, f))
                .transpose()?;
            let audio = if r.pcm.is_empty() {
                Vec::new()
            } else {
                audio::encode(&g, &r.pcm)?
            };
            conditions.push(Condition {
                kind: r.kind,
                video,
                audio,
            });
        }
        let mut s = Sequence::new(
            tags,
            grid,
            (frames * 5 + 1) / 3,
            conditions,
            options.seed,
            ANCHOR_TIME,
        );
        trace("h3.initial.video", None, &s.video)?;
        trace("h3.initial.audio", None, &s.audio)?;
        trace("h3.positions", None, s.positions.as_flattened())?;
        #[cfg(feature = "parity-trace")]
        trace(
            "h3.tags",
            None,
            &s.tags.iter().map(|&x| x as f32).collect::<Vec<_>>(),
        )?;
        let vs = layout::schedule(options.steps, options.flow_shift);
        let as_ = layout::schedule(options.steps, options.audio_flow_shift);
        transformer::denoise(&g, self.variant, &mut s, &text, &vs, &as_, ANCHOR_TIME)?;
        let (z, a) = s.output();
        let video = video::decode(&g, &z, grid)?;
        let pcm = audio::decode(&g, &a)?;
        Ok(Output { video, pcm })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalization_preserves_last_resampled_stereo_pair() {
        let opts = Options {
            frames: 22,
            ..Options::default()
        };
        // Run torchaudio.transforms.Resample(rate, 32000) on a constant
        // stereo input cut to 22/24 s. The last sample lies in the filter tail.
        for (rate, samples, last) in [(44_100, 40_425, 0.23433925), (48_000, 44_000, 0.25012726)] {
            let mut track = Reference {
                kind: Kind::Audio,
                frames: None,
                pcm: audio::resample_reference(vec![0.5; 2 * samples], rate),
            };
            normalize(std::slice::from_mut(&mut track), (32, 32), &opts).unwrap();
            assert_eq!(track.pcm.len(), 2 * 29_334);
            for &value in track.pcm.last_chunk::<2>().unwrap() {
                assert!((value - last).abs() < 2e-5, "{rate} Hz: {value}");
            }
        }
    }
}
