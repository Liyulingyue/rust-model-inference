//! The baked, prompt-free Kandinsky ImageSR 2.0 VAE and flow transformer.
mod dit;
mod math;
mod tiling;
mod vae;

use super::DiffusionRgb;
use crate::compute::linear::LinearExecutor;
use crate::compute::ComputePolicy;
use crate::core::tensor::{MetaValue, TensorSource};
use crate::format::ggufrs::{open_model_source, ComponentRole};
use crate::format::safetensors::SafetensorSource;
use crate::ComputePool;
use image::RgbImage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const ARCH: &str = "kandinsky-imagesr";
const TILE: usize = 1024;
const LATENT: usize = TILE >> (vae::BLOCK_OUT_CHANNELS.len() - 1);
const LATENT_CHANNELS: usize = 16;
const VAE_SCALE: f64 = 0.3611;
const WEIGHTS: &str = "diffusion_pytorch_model.safetensors";
const TRANSFORMER_CLASS: &str = "KandinskyImageSRBakedTransformer3DModel";
const DEFAULT_CREATIVITY: usize = 4;
const CREATIVITY_PRESETS: [(usize, [f64; 9]); 3] = [
    (
        1,
        [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118],
    ),
    (2, [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30]),
    (
        4,
        [
            0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38,
        ],
    ),
];
const TIMESTEPS: [f64; 26] = [
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18,
    0.1885, 0.207, 0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
];

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    pub upscale_factor: usize,
    pub creativity: Option<usize>,
    pub one_step_t: Option<f64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            upscale_factor: 4,
            creativity: None,
            one_step_t: None,
        }
    }
}

impl Options {
    fn timestep(self) -> Result<(usize, f32), String> {
        let (_, presets) = CREATIVITY_PRESETS
            .iter()
            .find(|(factor, _)| *factor == self.upscale_factor)
            .ok_or("upscale_factor must be 1, 2 or 4")?;
        let t = match (self.creativity, self.one_step_t) {
            (Some(_), Some(_)) => {
                return Err("creativity and one_step_t are mutually exclusive".into())
            }
            (Some(level), None) => *presets
                .get(level)
                .ok_or("creativity must be between 0 and 8")?,
            (None, Some(value)) => value,
            (None, None) => presets[DEFAULT_CREATIVITY],
        };
        let index = TIMESTEPS
            .iter()
            .position(|v| (v - t).abs() <= 1e-6)
            .ok_or_else(|| format!("one_step_t={t} is not in the baked schedule"))?;
        Ok((index, t as f32))
    }

    pub fn validate(self) -> Result<(), String> {
        self.timestep().map(|_| ())
    }

    /// The output's size, checked against the CLI's limits.
    pub fn dimensions(self, width: u32, height: u32) -> Result<(usize, usize), String> {
        self.dimensions_within(width, height, OutputLimits::CLI)
    }

    /// The output's size, checked against `limits`.
    ///
    /// The pixel count is the historical limit. The side and the tile count
    /// are what keep an extreme aspect ratio from turning into tens of
    /// thousands of tiles: 64 Mi pixels on a single row is 65 536 tiles.
    pub fn dimensions_within(
        self,
        width: u32,
        height: u32,
        limits: OutputLimits,
    ) -> Result<(usize, usize), String> {
        let side = |input: u32| (input as usize).checked_mul(self.upscale_factor);
        let (w, h) = side(width)
            .zip(side(height))
            .ok_or_else(|| "Kandinsky ImageSR output size overflows".to_string())?;
        if w == 0 || h == 0 {
            return Err("Kandinsky ImageSR requires a nonempty output".into());
        }
        if w.checked_mul(h).is_none_or(|area| area > limits.max_pixels) {
            return Err(format!(
                "Kandinsky ImageSR output is limited to {} pixels on this endpoint",
                limits.max_pixels
            ));
        }
        if w.max(h) > limits.max_side {
            return Err(format!(
                "Kandinsky ImageSR output's longest side is limited to {} pixels on this endpoint",
                limits.max_side
            ));
        }
        let tiles = tile_count(w, h);
        if tiles > limits.max_tiles {
            return Err(format!(
                "Kandinsky ImageSR output would need {tiles} tiles; this endpoint allows {}",
                limits.max_tiles
            ));
        }
        Ok((w, h))
    }
}

/// How many 1024-pixel tiles an output of `width` by `height` needs.
///
/// The tiling overlaps, so this is the count of the tiles the renderer walks
/// over; it is an upper bound on the work, which is what a limit needs.
pub fn tile_count(width: usize, height: usize) -> usize {
    let tiles = |length: usize| length.div_ceil(TILE).max(1);
    tiles(width).saturating_mul(tiles(height))
}

/// The output limits one request has to stay inside.
///
/// The CLI is a local tool: the user asked for the picture, so it gets the
/// historical wide limit. The HTTP endpoint serves strangers, and one request
/// holds the only generation slot for as long as it runs, so it gets tighter
/// ones.
#[derive(Clone, Copy, Debug)]
pub struct OutputLimits {
    /// The output's pixel count.
    pub max_pixels: usize,
    /// The output's longest side, in pixels.
    pub max_side: usize,
    /// How many tiles the output may need.
    pub max_tiles: usize,
}

impl OutputLimits {
    /// The CLI's limits: the historical 64 Mi pixels and nothing else.
    pub const CLI: Self = Self {
        max_pixels: 64 * 1024 * 1024,
        max_side: usize::MAX,
        max_tiles: usize::MAX,
    };
    /// The HTTP endpoint's limits.
    ///
    /// 16 Mi pixels is four times the input limit's area, 8192 pixels a side
    /// is eight 1024-pixel tiles, and 1024 tiles is a render that finishes in
    /// minutes rather than hours.
    pub const HTTP: Self = Self {
        max_pixels: 16 * 1024 * 1024,
        max_side: 8192,
        max_tiles: 1024,
    };
}

pub struct Model {
    transformer: Box<dyn TensorSource>,
    vae: SafetensorSource,
    pool: Arc<ComputePool>,
    policy: ComputePolicy,
}

impl Model {
    pub fn open(
        path: &Path,
        vae: Option<&Path>,
        threads: usize,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        policy.check_build()?;
        if threads == 0 {
            return Err("Kandinsky ImageSR requires at least one thread".into());
        }
        if policy == ComputePolicy::Vulkan && crate::ops::scalar_mode() {
            return Err("Kandinsky ImageSR strict Vulkan cannot run in scalar mode".into());
        }
        #[cfg(feature = "vulkan")]
        if policy == ComputePolicy::Vulkan {
            policy.context().map_err(|e| e.to_string())?;
        }
        let (transformer, config, vae_base): (Box<dyn TensorSource>, Value, _) = if path.is_dir() {
            let config = read_json(&path.join("model_index.json"))?;
            let timesteps = CREATIVITY_PRESETS
                .iter()
                .map(|(factor, levels)| (factor.to_string(), json!(levels[DEFAULT_CREATIVITY])))
                .collect();
            require(
                &config,
                &[
                    ("_class_name", json!("KandinskyImageSRPipeline")),
                    (
                        "transformer",
                        json!(["kandinsky_image_sr", TRANSFORMER_CLASS]),
                    ),
                    ("vae", json!(["diffusers", "AutoencoderKL"])),
                    (
                        "upscale_factors",
                        json!(CREATIVITY_PRESETS.map(|(factor, _)| factor)),
                    ),
                    ("one_step_t_by_factor", Value::Object(timesteps)),
                    ("tile_size", json!(TILE)),
                    ("overlap", json!(1.0 / tiling::OVERLAP_DIVISOR as f64)),
                    ("scale_factor", json!([1.0, 1.0, 1.0])),
                    ("text_sequence_length", json!(4)),
                ],
                "model_index",
            )?;
            let dit = path.join("transformer");
            let config = read_json(&dit.join("config.json"))?;
            require(
                &config,
                &[("_class_name", json!(TRANSFORMER_CLASS))],
                "transformer",
            )?;
            (
                Box::new(SafetensorSource::open(&[dit.join(WEIGHTS)])?),
                config,
                path.join("vae"),
            )
        } else {
            let source = open_model_source(path, ComponentRole::Llm).map_err(|e| e.to_string())?;
            if source
                .metadata("general.architecture")
                .and_then(MetaValue::to_string_val)
                != Some(ARCH)
            {
                return Err(format!("Expected a {ARCH} GGUF transformer"));
            }
            let config = source
                .metadata("kandinsky-imagesr.transformer_config")
                .and_then(MetaValue::to_string_val)
                .ok_or("Missing kandinsky-imagesr.transformer_config metadata")?;
            let config = serde_json::from_str(config)
                .map_err(|e| format!("Invalid GGUF transformer config: {e}"))?;
            (source, config, path.with_file_name("vae"))
        };
        require(
            &config,
            &[
                ("attention_type", json!("regular")),
                ("axes_dims", json!(dit::AXES_DIMS)),
                ("baked_latent_size", json!(LATENT)),
                ("baked_timesteps", json!(TIMESTEPS)),
                ("baked_visual_modulation", json!(true)),
                ("ff_dim", json!(dit::FF)),
                ("in_visual_dim", json!(LATENT_CHANNELS)),
                ("out_visual_dim", json!(LATENT_CHANNELS)),
                ("model_dim", json!(dit::WIDTH)),
                ("num_visual_blocks", json!(dit::BLOCKS)),
                ("patch_size", json!([1, dit::PATCH_SIDE, dit::PATCH_SIDE])),
                ("time_dim", json!(dit::TIME_WIDTH)),
                ("visual_cond", json!(false)),
            ],
            "transformer",
        )?;
        let vae_path = vae.map_or(vae_base, Path::to_path_buf);
        let vae_path = if vae_path.is_file() {
            vae_path
        } else {
            vae_path.join(WEIGHTS)
        };
        let config = read_json(&vae_path.with_file_name("config.json")).map_err(|e| {
            format!("Kandinsky ImageSR needs the FLUX.1 VAE (provide --vae if separate): {e}")
        })?;
        validate_vae_config(&config)?;
        let vae = SafetensorSource::open(&[vae_path])?;
        dit::Dit::load(transformer.as_ref())?;
        vae::Vae::load(&vae)?;
        Ok(Self {
            transformer,
            vae,
            pool: Arc::new(ComputePool::new(threads)),
            policy,
        })
    }

    /// Render the image at `options`'s scale.
    ///
    /// `limits` says how big the output may be, and `cancelled` is asked
    /// between the tiles: a request that timed out or whose client went
    /// away stops at the next tile boundary instead of running for hours.
    pub fn upscale(
        &self,
        image: &RgbImage,
        options: Options,
        limits: OutputLimits,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<DiffusionRgb, String> {
        ensure_active(cancelled)?;
        let profile = std::env::var_os("RMI_KANDINSKY_PROFILE").is_some();
        let started = Instant::now();
        let (step, t) = options.timestep()?;
        let (width, height) = options.dimensions_within(image.width(), image.height(), limits)?;
        let factor = options.upscale_factor;
        let vae_scale = VAE_SCALE as f32;
        let lq = TILE / factor;
        let tops = tiling::positions(image.height() as usize, lq);
        let lefts = tiling::positions(image.width() as usize, lq);
        let dit = dit::Dit::load(self.transformer.as_ref())?;
        let vae = vae::Vae::load(&self.vae)?;
        let mut attention = math::Attention::new(&self.pool, self.policy)?;
        let mut dit_exec = LinearExecutor::new(self.policy, dit.bindings(), 512, self.pool.clone())
            .map_err(|e| e.to_string())?;
        let mut vae_exec =
            LinearExecutor::new(self.policy, vae.bindings(), 2048, self.pool.clone())
                .map_err(|e| e.to_string())?;
        let loaded = Instant::now();
        #[cfg(feature = "vulkan")]
        {
            dit_exec.enable_tiled_q8_and_k(512);
            vae_exec.enable_tiled_q8_and_k(2048);
        }
        // ImageSR makes roughly 12k device projections per tile. The shared
        // full CPU cross-check would duplicate all BF16 projection work, so it
        // stays opt-in for other models; strict Vulkan parity is covered by the
        // same-weight validation matrix rather than an always-on projection check.
        if self.policy == ComputePolicy::Vulkan
            && !(dit_exec.uses_vulkan() && vae_exec.uses_vulkan())
        {
            return Err("Kandinsky ImageSR strict Vulkan requires both DiT and VAE projections on the device".into());
        }
        log::info!(
            "Kandinsky ImageSR scale={factor} timestep={t} tiles={}x{} DiT Vulkan={} VAE Vulkan={}",
            lefts.len(),
            tops.len(),
            dit_exec.uses_vulkan(),
            vae_exec.uses_vulkan()
        );
        let mut blend = tiling::Blend::new(width, height);
        let latent_shape = [LATENT_CHANNELS, LATENT, LATENT];
        let mut encode_time = std::time::Duration::ZERO;
        let mut dit_time = std::time::Duration::ZERO;
        let mut decode_time = std::time::Duration::ZERO;
        for (row, &top) in tops.iter().enumerate() {
            let wy = tiling::hann(row == 0, row + 1 == tops.len());
            for (col, &left) in lefts.iter().enumerate() {
                ensure_active(cancelled)?;
                let wx = tiling::hann(col == 0, col + 1 == lefts.len());
                let pixels = tiling::tile(image, top, left, factor);
                trace("tile", None, &[vae::IMAGE_CHANNELS, TILE, TILE], &pixels);
                let stage = Instant::now();
                let mut latent = vae.encode(
                    &mut vae::Run {
                        linear: &mut vae_exec,
                        attention: &mut attention,
                        pool: &self.pool,
                        bf16_stats: true,
                        cancelled,
                    },
                    &pixels,
                )?;
                encode_time += stage.elapsed();
                if profile {
                    vae::dump_conv_profile("encode");
                    crate::ops::nn::dump_attention_profile("encode");
                    #[cfg(feature = "vulkan")]
                    crate::vulkan::ops::dump_linear_profile();
                }
                ensure_active(cancelled)?;
                for value in &mut latent {
                    *value *= vae_scale;
                }
                trace("vae.encoded", None, &latent_shape, &latent);
                let stage = Instant::now();
                let prediction = dit.forward(
                    &latent,
                    step,
                    &mut dit_exec,
                    &mut attention,
                    &self.pool,
                    cancelled,
                )?;
                dit_time += stage.elapsed();
                if profile {
                    crate::ops::nn::dump_attention_profile("dit");
                    #[cfg(feature = "vulkan")]
                    crate::vulkan::ops::dump_linear_profile();
                }
                ensure_active(cancelled)?;
                trace("dit.prediction", None, &latent_shape, &prediction);
                for (z, v) in latent.iter_mut().zip(prediction) {
                    *z -= t * v;
                }
                trace("latent.corrected", None, &latent_shape, &latent);
                // This pipeline uses the VAE scale only. Its config's shift is not applied.
                for value in &mut latent {
                    *value = math::bf16(*value / vae_scale);
                }
                let stage = Instant::now();
                let decoded = vae.decode(
                    &mut vae::Run {
                        linear: &mut vae_exec,
                        attention: &mut attention,
                        pool: &self.pool,
                        bf16_stats: false,
                        cancelled,
                    },
                    &latent,
                )?;
                decode_time += stage.elapsed();
                if profile {
                    vae::dump_conv_profile("decode");
                    crate::ops::nn::dump_attention_profile("decode");
                    #[cfg(feature = "vulkan")]
                    crate::vulkan::ops::dump_linear_profile();
                }
                ensure_active(cancelled)?;
                super::common::require_finite(&decoded, "Kandinsky ImageSR VAE output")?;
                trace(
                    "vae.decoded",
                    None,
                    &[vae::IMAGE_CHANNELS, TILE, TILE],
                    &decoded,
                );
                blend.add(&decoded, top * factor, left * factor, &wy, &wx);
            }
        }
        if profile {
            let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1000.0;
            eprintln!(
                "[KANDINSKY-PROFILE] load {:.1}ms encode {:.1}ms dit {:.1}ms decode {:.1}ms total {:.1}ms",
                ms(loaded.duration_since(started)),
                ms(encode_time),
                ms(dit_time),
                ms(decode_time),
                ms(started.elapsed()),
            );
        }
        Ok(DiffusionRgb {
            width: width as u32,
            height: height as u32,
            bytes: blend.finish(),
        })
    }
}

fn ensure_active(cancelled: &dyn Fn() -> bool) -> Result<(), String> {
    if cancelled() {
        Err("Kandinsky ImageSR inference cancelled".into())
    } else {
        Ok(())
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("Parse {}: {e}", path.display()))
}

fn validate_vae_config(config: &Value) -> Result<(), String> {
    require(
        config,
        &[
            ("_class_name", json!("AutoencoderKL")),
            ("in_channels", json!(vae::IMAGE_CHANNELS)),
            ("out_channels", json!(vae::IMAGE_CHANNELS)),
            ("latent_channels", json!(LATENT_CHANNELS)),
            ("block_out_channels", json!(vae::BLOCK_OUT_CHANNELS)),
            (
                "down_block_types",
                json!(vec!["DownEncoderBlock2D"; vae::BLOCK_OUT_CHANNELS.len()]),
            ),
            (
                "up_block_types",
                json!(vec!["UpDecoderBlock2D"; vae::BLOCK_OUT_CHANNELS.len()]),
            ),
            ("layers_per_block", json!(vae::LAYERS_PER_BLOCK)),
            ("norm_num_groups", json!(vae::GROUPS)),
            ("mid_block_add_attention", json!(true)),
            ("act_fn", json!("silu")),
            ("use_post_quant_conv", json!(false)),
            ("use_quant_conv", json!(false)),
            ("sample_size", json!(TILE)),
            ("scaling_factor", json!(VAE_SCALE)),
            ("shift_factor", json!(0.1159)),
            ("latents_mean", Value::Null),
            ("latents_std", Value::Null),
            ("force_upcast", json!(true)),
        ],
        "FLUX.1 VAE",
    )
}

fn require(json: &Value, fields: &[(&str, Value)], component: &str) -> Result<(), String> {
    for (key, expected) in fields {
        let actual = json
            .get(*key)
            .ok_or_else(|| format!("Missing Kandinsky ImageSR {component} {key}"))?;
        if actual != expected {
            return Err(format!(
                "Invalid Kandinsky ImageSR {component} {key}: got {actual}, expected {expected}"
            ));
        }
    }
    Ok(())
}

fn trace(_name: &str, _layer: Option<usize>, _shape: &[usize], _values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::checkpoint(
        &format!("kandinsky_imagesr.{_name}"),
        _layer,
        _shape,
        _values,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The HTTP endpoint's limits are the point of this change: a request
    /// that a stranger sends must not be able to hold the only generation
    /// slot for hours, and the CLI keeps the wide limit it always had.
    #[test]
    fn the_output_limits_separate_the_endpoint_from_the_cli() {
        let options = Options {
            upscale_factor: 4,
            ..Options::default()
        };
        // 2048×2048 becomes 8192×8192 = 64 Mi pixels: the CLI's historical
        // limit, four times the endpoint's.
        assert!(options
            .dimensions_within(2048, 2048, OutputLimits::CLI)
            .is_ok());
        let rejected = options
            .dimensions_within(2048, 2048, OutputLimits::HTTP)
            .expect_err("the endpoint rejects 64 Mi pixels");
        assert!(rejected.contains("pixels"), "{rejected}");
    }

    /// The pixel count alone does not bound the work: a long, thin output
    /// needs one tile per 1024 pixels, so 64 Mi pixels on one row is 65 536
    /// tiles. The tile limit is what stops that.
    #[test]
    fn the_tile_limit_bounds_an_extreme_aspect_ratio() {
        let options = Options {
            upscale_factor: 4,
            ..Options::default()
        };
        let limits = OutputLimits {
            max_pixels: 64 * 1024 * 1024,
            max_side: usize::MAX,
            max_tiles: 4,
        };
        // 4096×1024 is four tiles.
        assert_eq!(tile_count(4096, 1024), 4);
        assert!(options.dimensions_within(1024, 256, limits).is_ok());
        // 4096×2048 is eight.
        let rejected = options
            .dimensions_within(1024, 512, limits)
            .expect_err("eight tiles are over the limit");
        assert!(rejected.contains("tiles"), "{rejected}");
    }

    /// One row of output is 65 536 tiles for 64 Mi pixels, and the endpoint's
    /// side limit is what stops a long, thin output: the CLI keeps the wide
    /// limit it always had.
    #[test]
    fn a_single_row_output_is_what_the_limits_are_for() {
        assert_eq!(tile_count(64 * 1024 * 1024, 1), 64 * 1024);
        let options = Options {
            upscale_factor: 4,
            ..Options::default()
        };
        // 4096×1 becomes 16384×4: four tiles, but a 16 384-pixel side.
        assert!(options
            .dimensions_within(4096, 1, OutputLimits::CLI)
            .is_ok());
        let rejected = options
            .dimensions_within(4096, 1, OutputLimits::HTTP)
            .expect_err("the endpoint rejects a 16384-pixel side");
        assert!(rejected.contains("side"), "{rejected}");
    }

    #[test]
    fn rejects_vae_configs_that_differ_from_the_published_contract() {
        let released = json!({
            "_class_name": "AutoencoderKL",
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": [128, 256, 512, 512],
            "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"],
            "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
            "layers_per_block": 2,
            "norm_num_groups": 32,
            "mid_block_add_attention": true,
            "act_fn": "silu",
            "use_post_quant_conv": false,
            "use_quant_conv": false,
            "sample_size": 1024,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
            "latents_mean": null,
            "latents_std": null,
            "force_upcast": true
        });
        validate_vae_config(&released).unwrap();
        for field in ["latents_mean", "latents_std"] {
            let mut config = released.clone();
            config.as_object_mut().unwrap().remove(field);
            let error = validate_vae_config(&config).expect_err("missing VAE field must fail");
            assert_eq!(
                error,
                format!("Missing Kandinsky ImageSR FLUX.1 VAE {field}")
            );
        }
        for (field, value) in [
            ("force_upcast", json!(false)),
            ("sample_size", json!(512)),
            ("scaling_factor", json!(0.18215)),
            ("shift_factor", json!(0.5)),
            ("latents_mean", json!([0.0])),
            ("latents_std", json!([1.0])),
        ] {
            let mut config = released.clone();
            config[field] = value;
            let error = validate_vae_config(&config)
                .expect_err(&format!("changed {field} should be rejected"));
            assert!(error.contains(field), "{error}");
        }
    }

    #[test]
    fn resolves_calibrated_defaults_and_rejects_unbaked_strength() {
        for (upscale_factor, expected) in [(1, 0.05), (2, 0.15), (4, 0.244)] {
            let o = Options {
                upscale_factor,
                ..Options::default()
            };
            assert_eq!(o.timestep().unwrap().1.to_bits(), f32::to_bits(expected));
            assert_eq!(
                o.dimensions(7, 5).unwrap(),
                (7 * upscale_factor, 5 * upscale_factor)
            );
        }
        let mut o = Options {
            upscale_factor: 1,
            creativity: Some(8),
            one_step_t: None,
        };
        assert_eq!(o.timestep().unwrap().0, 10);
        o.one_step_t = Some(0.244);
        assert!(o.validate().is_err());
        o.creativity = None;
        o.one_step_t = Some(0.123);
        assert!(o.validate().is_err());
        assert!(o.dimensions(u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn cancellation_is_reported_before_work_starts() {
        assert_eq!(
            ensure_active(&|| true).unwrap_err(),
            "Kandinsky ImageSR inference cancelled"
        );
        ensure_active(&|| false).unwrap();
    }
}
