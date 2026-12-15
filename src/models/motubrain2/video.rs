//! The released 48-channel Wan2.2 VAE and Motubrain's per-view video token layout.

use super::config::MAX_TOKENS;
use crate::compute::ComputePolicy;
use crate::core::tensor::{MetaValue, TensorInfo, TensorSource};
use crate::core::thread_pool::ComputePool;
use crate::format::safetensors::SafetensorSource;
use crate::models::diffusion::dreamx::video_vae::{VideoLatent, Wan22Vae};
use image::RgbImage;
use std::{io::Read, path::Path, sync::Arc};

const CHANNELS: usize = 48;
const SPATIAL_STRIDE: usize = 16;
const TEMPORAL_STRIDE: usize = 4;
const CAMERAS: usize = 3;
const TENSORS: usize = 196;

pub(super) struct VideoCodec {
    vae: Wan22Vae,
    policy: ComputePolicy,
}

impl VideoCodec {
    pub(super) fn open(
        path: &Path,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        if policy == ComputePolicy::Vulkan {
            return Err(
                "Motubrain Wan2.2 VAE supports CPU and Auto; its operators need a CPU fallback"
                    .into(),
            );
        }
        let config_path = path.join("config.json");
        let mut config = String::new();
        std::fs::File::open(&config_path)
            .and_then(|file| file.take(65_537).read_to_string(&mut config))
            .map_err(|error| format!("Read {}: {error}", config_path.display()))?;
        if config.len() > 65_536 {
            return Err("Motubrain Wan2.2 VAE config exceeds 64 KiB".into());
        }
        let source = SafetensorSource::open(&[path.join("diffusion_pytorch_model.safetensors")])?;
        if source.len() != TENSORS {
            return Err(format!(
                "Motubrain Wan2.2 VAE requires {TENSORS} tensors, got {}",
                source.len()
            ));
        }
        let vae = Wan22Vae::load_diffusers(Arc::new(DiffusersSource(source)), pool, &config)
            .map_err(|error| format!("Motubrain Wan2.2 VAE: {error}"))?;
        #[cfg(feature = "vulkan")]
        let policy = if policy == ComputePolicy::Auto && !crate::ops::scalar_mode() {
            if policy
                .context()
                .map_err(|error| error.to_string())?
                .is_some()
            {
                crate::ops::enable_gpu();
                ComputePolicy::Auto
            } else {
                ComputePolicy::Cpu
            }
        } else {
            ComputePolicy::Cpu
        };
        #[cfg(not(feature = "vulkan"))]
        let policy = ComputePolicy::Cpu;
        Ok(Self { vae, policy })
    }

    /// Clips contain synchronized RGB frames at the dimensions selected by the
    /// robot profile. The Base uses unit latent patches and per-view RoPE.
    pub(super) fn encode(
        &self,
        clips: &[Vec<RgbImage>],
        view_ids: &[usize],
        latent_frames: usize,
    ) -> Result<EncodedVideo, String> {
        let (metadata, observed_frames) =
            EncodedVideoMetadata::from_clips(clips, view_ids, latent_frames)?;
        let _scope = self.policy.enter_legacy_scope();
        let mut output = EncodedVideo::new(metadata);
        for (index, clip) in clips.iter().enumerate() {
            let view = output.metadata.views[index];
            let latent = self.vae.encode_frames_diffusers(clip)?;
            if latent.shape()[1] != observed_frames {
                return Err("Unexpected Motubrain Wan2.2 temporal compression".into());
            }
            output.append(view, &latent)?;
        }
        Ok(output)
    }

    /// Decode each view from its complete causal latent sequence, including the
    /// observed prefix. Results retain the order of the cameras given to encode.
    pub(super) fn decode(
        &self,
        video: &[Vec<f32>],
        metadata: &EncodedVideoMetadata,
    ) -> Result<Vec<Vec<RgbImage>>, String> {
        if video.len() != metadata.token_count
            || video
                .iter()
                .any(|row| row.len() != CHANNELS || row.iter().any(|value| !value.is_finite()))
        {
            return Err(format!(
                "Motubrain video decode needs {} rows of {CHANNELS} finite values",
                metadata.token_count
            ));
        }
        let _scope = self.policy.enter_legacy_scope();
        let mut video = video;
        let mut clips = Vec::with_capacity(metadata.views.len());
        for &view in &metadata.views {
            let (rows, rest) = video.split_at(view.tokens(metadata.latent_frames));
            video = rest;
            let latent = view.unpack(rows, metadata.latent_frames)?;
            let frames = self.vae.decode_frames_diffusers(&latent)?;
            let expected_frames = 1 + TEMPORAL_STRIDE * (metadata.latent_frames - 1);
            let expected_size = (
                (view.width * SPATIAL_STRIDE) as u32,
                (view.height * SPATIAL_STRIDE) as u32,
            );
            if frames.len() != expected_frames
                || frames
                    .iter()
                    .any(|frame| frame.dimensions() != expected_size)
            {
                return Err("Unexpected decoded Motubrain Wan2.2 frame geometry".into());
            }
            clips.push(frames);
        }
        Ok(clips)
    }
}

pub(super) struct EncodedVideo {
    pub(super) video: Vec<Vec<f32>>,
    pub(super) positions: Vec<[u32; 3]>,
    pub(super) observed: Vec<bool>,
    pub(super) view_ids: Vec<usize>,
    pub(super) metadata: EncodedVideoMetadata,
}

impl EncodedVideo {
    fn new(metadata: EncodedVideoMetadata) -> Self {
        let count = metadata.token_count;
        Self {
            video: Vec::with_capacity(count),
            positions: Vec::with_capacity(count),
            observed: Vec::with_capacity(count),
            view_ids: Vec::with_capacity(count),
            metadata,
        }
    }

    fn append(&mut self, view: CameraGeometry, latent: &VideoLatent) -> Result<(), String> {
        let [channels, observed_frames, height, width] = latent.shape();
        if channels != CHANNELS
            || [height, width] != [view.height, view.width]
            || !(1..=self.metadata.latent_frames).contains(&observed_frames)
        {
            return Err("Unexpected Motubrain Wan2.2 latent shape".into());
        }
        let plane = view.tokens(observed_frames);
        let data = latent.as_slice();
        for time in 0..self.metadata.latent_frames {
            for y in 0..height {
                for x in 0..width {
                    let visible = time < observed_frames;
                    let row = if visible {
                        let index = (time * height + y) * width + x;
                        (0..CHANNELS).map(|c| data[c * plane + index]).collect()
                    } else {
                        vec![0.0; CHANNELS]
                    };
                    self.video.push(row);
                    self.positions.push([time as u32, y as u32, x as u32]);
                    self.observed.push(visible);
                    self.view_ids.push(view.id);
                }
            }
        }
        Ok(())
    }
}

pub(super) struct EncodedVideoMetadata {
    views: Vec<CameraGeometry>,
    latent_frames: usize,
    token_count: usize,
}

impl EncodedVideoMetadata {
    fn from_clips(
        clips: &[Vec<RgbImage>],
        view_ids: &[usize],
        latent_frames: usize,
    ) -> Result<(Self, usize), String> {
        if clips.is_empty() || clips.len() != view_ids.len() || clips.len() > CAMERAS {
            return Err("Motubrain needs one to three clips with one view ID per clip".into());
        }
        let n_frames = clips[0].len();
        if n_frames == 0 || !(n_frames - 1).is_multiple_of(TEMPORAL_STRIDE) {
            return Err(
                "Motubrain camera clips need one plus a multiple of four RGB frames".into(),
            );
        }
        let observed_frames = 1 + (n_frames - 1) / TEMPORAL_STRIDE;
        if latent_frames < observed_frames || latent_frames > MAX_TOKENS {
            return Err(
                "Motubrain latent horizon must fit the observed video within 4096 tokens".into(),
            );
        }
        let mut seen = [false; CAMERAS];
        let mut views = Vec::with_capacity(clips.len());
        let mut token_count = 0_usize;
        for (clip, &id) in clips.iter().zip(view_ids) {
            if id >= CAMERAS || seen[id] {
                return Err("Motubrain view IDs must be distinct and between zero and two".into());
            }
            seen[id] = true;
            if clip.len() != n_frames {
                return Err("Motubrain camera clips must have the same number of frames".into());
            }
            let dimensions = clip[0].dimensions();
            let (width, height) = (dimensions.0 as usize, dimensions.1 as usize);
            if width == 0
                || height == 0
                || !width.is_multiple_of(SPATIAL_STRIDE)
                || !height.is_multiple_of(SPATIAL_STRIDE)
                || clip.iter().any(|frame| frame.dimensions() != dimensions)
            {
                return Err("Frames within a Motubrain camera clip need matching positive dimensions divisible by 16".into());
            }
            let view = CameraGeometry {
                id,
                height: height / SPATIAL_STRIDE,
                width: width / SPATIAL_STRIDE,
            };
            token_count = view
                .height
                .checked_mul(view.width)
                .and_then(|pixels| pixels.checked_mul(latent_frames))
                .and_then(|tokens| tokens.checked_add(token_count))
                .filter(|&tokens| tokens <= MAX_TOKENS)
                .ok_or("Motubrain camera clips exceed the 4096 video token limit")?;
            views.push(view);
        }
        Ok((
            Self {
                views,
                latent_frames,
                token_count,
            },
            observed_frames,
        ))
    }
}

#[derive(Clone, Copy)]
struct CameraGeometry {
    id: usize,
    height: usize,
    width: usize,
}

impl CameraGeometry {
    fn tokens(self, frames: usize) -> usize {
        frames * self.height * self.width
    }

    fn unpack(self, rows: &[Vec<f32>], frames: usize) -> Result<VideoLatent, String> {
        let plane = self.tokens(frames);
        let mut data = vec![0.0; CHANNELS * plane];
        for (index, row) in rows.iter().enumerate() {
            for (channel, &value) in row.iter().enumerate() {
                data[channel * plane + index] = value;
            }
        }
        VideoLatent::new(data, [CHANNELS, frames, self.height, self.width])
    }
}

struct DiffusersSource(SafetensorSource);

impl TensorSource for DiffusersSource {
    fn metadata(&self, _key: &str) -> Option<&MetaValue> {
        None
    }

    fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.0.tensor_info(&diffusers_name(name)?)
    }

    fn tensor_slice(&self, name: &str) -> Option<&[u8]> {
        self.0.tensor_slice(&diffusers_name(name)?)
    }
}

// Inverse of the shared-graph naming used by the Astronex Wan converter.
fn diffusers_name(name: &str) -> Option<String> {
    let parts: Vec<_> = name.strip_prefix("dreamx.video_vae.")?.split('.').collect();
    match parts.as_slice() {
        ["conv1", leaf @ ("weight" | "bias")] => Some(format!("quant_conv.{leaf}")),
        ["conv2", leaf @ ("weight" | "bias")] => Some(format!("post_quant_conv.{leaf}")),
        [side @ ("encoder" | "decoder"), "conv1", leaf @ ("weight" | "bias")] => {
            Some(format!("{side}.conv_in.{leaf}"))
        }
        [side @ ("encoder" | "decoder"), "head", "0", "gamma"] => {
            Some(format!("{side}.norm_out.gamma"))
        }
        [side @ ("encoder" | "decoder"), "head", "2", leaf @ ("weight" | "bias")] => {
            Some(format!("{side}.conv_out.{leaf}"))
        }
        [side @ ("encoder" | "decoder"), "middle", block @ ("0" | "2"), suffix @ ..] => {
            let block = if *block == "0" { 0 } else { 1 };
            let suffix = diffusers_residual(suffix)?;
            Some(format!("{side}.mid_block.resnets.{block}.{suffix}"))
        }
        [side @ ("encoder" | "decoder"), "middle", "1", suffix @ ..] => Some(format!(
            "{side}.mid_block.attentions.0.{}",
            suffix.join(".")
        )),
        ["encoder", "downsamples", stage, "downsamples", block, suffix @ ..] => {
            diffusers_stage("encoder", "down", stage, block, "2", suffix)
        }
        ["decoder", "upsamples", stage, "upsamples", block, suffix @ ..] => {
            diffusers_stage("decoder", "up", stage, block, "3", suffix)
        }
        _ => None,
    }
}

fn diffusers_stage(
    side: &str,
    direction: &str,
    stage: &str,
    block: &str,
    sampler: &str,
    suffix: &[&str],
) -> Option<String> {
    let stem = format!("{side}.{direction}_blocks.{stage}");
    if block == sampler {
        Some(format!("{stem}.{direction}sampler.{}", suffix.join(".")))
    } else {
        Some(format!(
            "{stem}.resnets.{block}.{}",
            diffusers_residual(suffix)?
        ))
    }
}

fn diffusers_residual(suffix: &[&str]) -> Option<&'static str> {
    Some(match suffix {
        ["residual", "0", "gamma"] => "norm1.gamma",
        ["residual", "2", "weight"] => "conv1.weight",
        ["residual", "2", "bias"] => "conv1.bias",
        ["residual", "3", "gamma"] => "norm2.gamma",
        ["residual", "6", "weight"] => "conv2.weight",
        ["residual", "6", "bias"] => "conv2.bias",
        ["residual", "shortcut", "weight"] => "conv_shortcut.weight",
        ["residual", "shortcut", "bias"] => "conv_shortcut.bias",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn camera_tokens_preserve_view_time_raster_and_channel_order() {
        let clips = [vec![RgbImage::new(32, 16)], vec![RgbImage::new(16, 32)]];
        let (meta, observed_frames) = EncodedVideoMetadata::from_clips(&clips, &[2, 0], 2).unwrap();
        assert_eq!(observed_frames, 1);
        let mut encoded = EncodedVideo::new(meta);
        for (index, channel_offset) in [(0, 0), (1, 1000)] {
            let view = encoded.metadata.views[index];
            let values = (0..96).map(|i| (i + channel_offset) as f32).collect();
            let latent = VideoLatent::new(values, [48, 1, view.height, view.width]).unwrap();
            encoded.append(view, &latent).unwrap();
        }
        assert_eq!(encoded.view_ids, [2, 2, 2, 2, 0, 0, 0, 0]);
        assert_eq!(
            encoded.observed,
            [true, true, false, false, true, true, false, false]
        );
        assert_eq!(
            encoded.positions,
            [
                [0, 0, 0],
                [0, 0, 1],
                [1, 0, 0],
                [1, 0, 1],
                [0, 0, 0],
                [0, 1, 0],
                [1, 0, 0],
                [1, 1, 0],
            ]
        );
        assert_eq!(&encoded.video[0][..4], &[0., 2., 4., 6.]);
        assert_eq!(&encoded.video[1][..4], &[1., 3., 5., 7.]);
        assert_eq!(&encoded.video[5][..4], &[1001., 1003., 1005., 1007.]);
        assert_eq!(encoded.video[2], vec![0.; 48]);
        assert_eq!(encoded.video[7], vec![0.; 48]);

        let restored = encoded.metadata.views[0]
            .unpack(&encoded.video[..4], 2)
            .unwrap();
        assert_eq!(restored.shape(), [48, 2, 1, 2]);
        assert_eq!(
            &restored.as_slice()[..12],
            &[0., 1., 0., 0., 2., 3., 0., 0., 4., 5., 0., 0.]
        );
    }

    #[test]
    fn rejects_invalid_camera_layouts_before_encoding() {
        let small = RgbImage::new(16, 16);
        let wide = RgbImage::new(16 * 64, 16 * 64);
        for (clips, ids, depth) in [
            (vec![], vec![], 4),
            (vec![vec![small.clone()]], vec![0], 0),
            (vec![vec![small.clone(), small.clone()]], vec![0], 4),
            (
                vec![vec![small.clone()], vec![small.clone()]],
                vec![0, 0],
                4,
            ),
            (vec![vec![small.clone()]], vec![3], 4),
            (
                vec![vec![small.clone()], vec![small.clone(); 5]],
                vec![0, 1],
                4,
            ),
            (vec![vec![small.clone(); 5]], vec![0], 1),
            (vec![vec![RgbImage::new(15, 16)]], vec![0], 4),
            (vec![vec![wide]], vec![0], 2),
        ] {
            assert!(EncodedVideoMetadata::from_clips(&clips, &ids, depth).is_err());
        }
    }

    #[test]
    fn rejects_strict_vulkan_before_opening_weights() {
        let error = VideoCodec::open(
            Path::new("no-vae-weights-needed"),
            Arc::new(ComputePool::new(1)),
            ComputePolicy::Vulkan,
        )
        .err()
        .unwrap();
        assert!(error.contains("supports CPU and Auto"), "{error}");
    }

    #[test]
    fn maps_diffusers_tensor_names_without_touching_weights() {
        for (canonical, released) in [
            ("quant_conv.weight", "conv1.weight"),
            ("post_quant_conv.bias", "conv2.bias"),
            ("encoder.conv_in.weight", "encoder.conv1.weight"),
            ("decoder.norm_out.gamma", "decoder.head.0.gamma"),
            (
                "encoder.mid_block.resnets.1.norm2.gamma",
                "encoder.middle.2.residual.3.gamma",
            ),
            (
                "decoder.mid_block.attentions.0.to_qkv.weight",
                "decoder.middle.1.to_qkv.weight",
            ),
            (
                "encoder.down_blocks.1.resnets.0.conv_shortcut.bias",
                "encoder.downsamples.1.downsamples.0.residual.shortcut.bias",
            ),
            (
                "decoder.up_blocks.2.resnets.1.conv2.weight",
                "decoder.upsamples.2.upsamples.1.residual.6.weight",
            ),
            (
                "encoder.down_blocks.2.downsampler.time_conv.weight",
                "encoder.downsamples.2.downsamples.2.time_conv.weight",
            ),
            (
                "decoder.up_blocks.0.upsampler.resample.1.bias",
                "decoder.upsamples.0.upsamples.3.resample.1.bias",
            ),
        ] {
            assert_eq!(
                diffusers_name(&format!("dreamx.video_vae.{released}")).as_deref(),
                Some(canonical)
            );
        }
        assert!(diffusers_name("encoder.conv1.weight").is_none());
        assert!(diffusers_name("dreamx.video_vae.encoder.middle.0.residual.1.weight").is_none());
    }

    #[derive(serde::Deserialize)]
    struct Reference {
        video: Vec<Vec<f32>>,
        positions: Vec<[u32; 3]>,
        observed: Vec<bool>,
        view_ids: Vec<usize>,
        decode_video: Vec<Vec<f32>>,
        pixels: Vec<Vec<u8>>,
    }

    #[test]
    #[ignore = "requires released Wan2.2 safetensors and video_reference.py output"]
    fn released_encoder_and_decoder_match_the_official_reference() {
        let directory = std::env::var("RMI_MOTUBRAIN_WAN").unwrap();
        let reference = std::env::var("RMI_MOTUBRAIN_WAN_REFERENCE").unwrap();
        let policy = match std::env::var("RMI_MOTUBRAIN_WAN_COMPUTE").as_deref() {
            Err(&std::env::VarError::NotPresent) | Ok("cpu") => ComputePolicy::Cpu,
            Ok("auto") => ComputePolicy::Auto,
            other => panic!("Expected RMI_MOTUBRAIN_WAN_COMPUTE=cpu or auto, got {other:?}"),
        };
        let expected: Reference =
            serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
        let steps = (0..5)
            .map(|t| {
                RgbImage::from_fn(32, 16, |x, y| {
                    Rgb([
                        ((11 * t + 5 * x + 3 * y) % 256) as u8,
                        ((19 * t + 2 * x + 7 * y) % 256) as u8,
                        ((37 * t + 9 * x + 13 * y) % 256) as u8,
                    ])
                })
            })
            .collect();
        let codec =
            VideoCodec::open(Path::new(&directory), Arc::new(ComputePool::new(4)), policy).unwrap();
        eprintln!(
            "Wan2.2 requested={policy:?} legacy_policy={:?}",
            codec.policy
        );
        #[cfg(feature = "vulkan")]
        let device = codec
            .policy
            .context()
            .unwrap()
            .map(|context| (context, context.compute_stats()));
        let encoded = codec.encode(&[steps], &[2], 3).unwrap();
        assert_eq!(encoded.positions, expected.positions);
        assert_eq!(encoded.observed, expected.observed);
        assert_eq!(encoded.view_ids, expected.view_ids);
        assert_eq!(encoded.video.len(), expected.video.len());
        let mut abs_max = 0.0_f64;
        let mut sum_error = 0.0_f64;
        let mut sum_ref = 0.0_f64;
        for (got, reference) in encoded.video.iter().zip(expected.video) {
            assert_eq!(got.len(), reference.len());
            for (&actual, target) in got.iter().zip(reference) {
                assert!(actual.is_finite() && target.is_finite());
                let error = f64::from(actual) - f64::from(target);
                abs_max = abs_max.max(error.abs());
                sum_error += error * error;
                sum_ref += f64::from(target).powi(2);
            }
        }
        let relative_rmse = (sum_error / sum_ref.max(1e-24)).sqrt();
        eprintln!("Wan2.2 encode max_abs={abs_max:.9} relative_rmse={relative_rmse:.9}");
        assert!(abs_max <= 0.003 && relative_rmse <= 0.0005);

        let decoded = codec
            .decode(&expected.decode_video, &encoded.metadata)
            .unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].len(), 9);
        assert_eq!(expected.pixels.len(), 9);
        let mut abs_max = 0_u8;
        let mut sum_error = 0.0_f64;
        let mut count = 0;
        for (got, reference) in decoded[0].iter().zip(expected.pixels) {
            assert_eq!(got.dimensions(), (32, 16));
            assert_eq!(got.as_raw().len(), reference.len());
            for (&actual, target) in got.as_raw().iter().zip(reference) {
                let error = actual.abs_diff(target);
                abs_max = abs_max.max(error);
                sum_error += f64::from(error).powi(2);
                count += 1;
            }
        }
        let rmse = (sum_error / f64::from(count)).sqrt();
        eprintln!("Wan2.2 decode pixel max_abs={abs_max} rmse={rmse:.9}");
        assert!(abs_max <= 1 && rmse <= 0.25);
        #[cfg(feature = "vulkan")]
        if let Some((context, before)) = device {
            eprintln!(
                "Wan2.2 device counters={:?}",
                context.compute_stats().since(before)
            );
        }
    }
}
