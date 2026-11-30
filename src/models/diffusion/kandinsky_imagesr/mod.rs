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

const ARCH: &str = "kandinsky-imagesr";
const TILE: usize = 1024;
const LATENT: usize = TILE / 8;
const LATENT_CHANNELS: usize = 16;
const SCALE: f32 = 0.3611;
const WEIGHTS: &str = "diffusion_pytorch_model.safetensors";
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
        let presets = match self.upscale_factor {
            1 => [0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118],
            2 => [0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30],
            4 => [
                0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38,
            ],
            _ => return Err("upscale_factor must be 1, 2 or 4".into()),
        };
        let t = match (self.creativity, self.one_step_t) {
            (Some(_), Some(_)) => {
                return Err("creativity and one_step_t are mutually exclusive".into())
            }
            (Some(level), None) => *presets
                .get(level)
                .ok_or("creativity must be between 0 and 8")?,
            (None, Some(value)) => value,
            (None, None) => presets[4],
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

    pub fn dimensions(self, width: u32, height: u32) -> Result<(usize, usize), String> {
        let side = |input: u32| (input as usize).checked_mul(self.upscale_factor);
        side(width)
            .zip(side(height))
            .filter(|&(w, h)| {
                w.checked_mul(h)
                    .is_some_and(|area| (1..=64 * 1024 * 1024).contains(&area))
            })
            .ok_or_else(|| {
                "Kandinsky ImageSR requires a nonempty output of at most 64 Mi pixels".into()
            })
    }
}

pub struct Model {
    transformer: Box<dyn TensorSource>,
    vae: SafetensorSource,
    pool: Arc<ComputePool>,
    cpu: rayon::ThreadPool,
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
            require(
                &config,
                &[
                    ("_class_name", json!("KandinskyImageSRPipeline")),
                    (
                        "transformer",
                        json!([
                            "kandinsky_image_sr",
                            "KandinskyImageSRBakedTransformer3DModel"
                        ]),
                    ),
                    ("vae", json!(["diffusers", "AutoencoderKL"])),
                    ("upscale_factors", json!([1, 2, 4])),
                    ("one_step_t_by_factor", json!({"1":0.05,"2":0.15,"4":0.244})),
                    ("tile_size", json!(TILE)),
                    ("overlap", json!(0.25)),
                    ("scale_factor", json!([1.0, 1.0, 1.0])),
                    ("text_sequence_length", json!(4)),
                ],
                "model_index",
            )?;
            let dit = path.join("transformer");
            let config = read_json(&dit.join("config.json"))?;
            require(
                &config,
                &[(
                    "_class_name",
                    json!("KandinskyImageSRBakedTransformer3DModel"),
                )],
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
                ("axes_dims", json!([32, 48, 48])),
                ("baked_latent_size", json!(LATENT)),
                ("baked_timesteps", json!(TIMESTEPS)),
                ("baked_visual_modulation", json!(true)),
                ("ff_dim", json!(10240)),
                ("in_visual_dim", json!(LATENT_CHANNELS)),
                ("out_visual_dim", json!(LATENT_CHANNELS)),
                ("model_dim", json!(dit::WIDTH)),
                ("num_visual_blocks", json!(50)),
                ("patch_size", json!([1, 2, 2])),
                ("time_dim", json!(512)),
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
        require(
            &config,
            &[
                ("_class_name", json!("AutoencoderKL")),
                ("in_channels", json!(3)),
                ("out_channels", json!(3)),
                ("latent_channels", json!(LATENT_CHANNELS)),
                ("block_out_channels", json!([128, 256, 512, 512])),
                (
                    "down_block_types",
                    json!([
                        "DownEncoderBlock2D",
                        "DownEncoderBlock2D",
                        "DownEncoderBlock2D",
                        "DownEncoderBlock2D"
                    ]),
                ),
                (
                    "up_block_types",
                    json!([
                        "UpDecoderBlock2D",
                        "UpDecoderBlock2D",
                        "UpDecoderBlock2D",
                        "UpDecoderBlock2D"
                    ]),
                ),
                ("layers_per_block", json!(2)),
                ("norm_num_groups", json!(32)),
                ("mid_block_add_attention", json!(true)),
                ("act_fn", json!("silu")),
                ("use_post_quant_conv", json!(false)),
                ("use_quant_conv", json!(false)),
                ("scaling_factor", json!(0.3611)),
            ],
            "FLUX.1 VAE",
        )?;
        let vae = SafetensorSource::open(&[vae_path])?;
        dit::Dit::load(transformer.as_ref())?;
        vae::Vae::load(&vae)?;
        let pool = Arc::new(ComputePool::new(threads));
        let cpu = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            transformer,
            vae,
            pool,
            cpu,
            policy,
        })
    }

    pub fn upscale(&self, image: &RgbImage, options: Options) -> Result<DiffusionRgb, String> {
        let (step, t) = options.timestep()?;
        let (width, height) = options.dimensions(image.width(), image.height())?;
        let factor = options.upscale_factor;
        let lq = TILE / factor;
        let tops = tiling::positions(image.height() as usize, lq);
        let lefts = tiling::positions(image.width() as usize, lq);
        let dit = dit::Dit::load(self.transformer.as_ref())?;
        let vae = vae::Vae::load(&self.vae)?;
        let mut attention = math::Attention::new(&self.cpu, self.policy)?;
        let mut dit_exec = LinearExecutor::new(self.policy, dit.bindings(), 512, self.pool.clone())
            .map_err(|e| e.to_string())?;
        let mut vae_exec =
            LinearExecutor::new(self.policy, vae.bindings(), 2048, self.pool.clone())
                .map_err(|e| e.to_string())?;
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
        for (row, &top) in tops.iter().enumerate() {
            let wy = tiling::hann(row == 0, row + 1 == tops.len());
            for (col, &left) in lefts.iter().enumerate() {
                let wx = tiling::hann(col == 0, col + 1 == lefts.len());
                let pixels = tiling::tile(image, top, left, factor);
                trace("tile", None, &[3, TILE, TILE], &pixels);
                let mut latent = vae.encode(
                    &mut vae::Run {
                        linear: &mut vae_exec,
                        attention: &mut attention,
                        cpu: &self.cpu,
                        bf16_stats: true,
                    },
                    &pixels,
                )?;
                for value in &mut latent {
                    *value *= SCALE;
                }
                trace("vae.encoded", None, &latent_shape, &latent);
                let prediction = dit.forward(&latent, step, &mut dit_exec, &mut attention)?;
                trace("dit.prediction", None, &latent_shape, &prediction);
                for (z, v) in latent.iter_mut().zip(prediction) {
                    *z -= t * v;
                }
                trace("latent.corrected", None, &latent_shape, &latent);
                // This pipeline uses the VAE scale only. Its config's shift is not applied.
                for value in &mut latent {
                    *value = math::bf16(*value / SCALE);
                }
                let decoded = vae.decode(
                    &mut vae::Run {
                        linear: &mut vae_exec,
                        attention: &mut attention,
                        cpu: &self.cpu,
                        bf16_stats: false,
                    },
                    &latent,
                )?;
                super::common::require_finite(&decoded, "Kandinsky ImageSR VAE output")?;
                trace("vae.decoded", None, &[3, TILE, TILE], &decoded);
                blend.add(&decoded, top * factor, left * factor, &wy, &wx);
            }
        }
        Ok(DiffusionRgb {
            width: width as u32,
            height: height as u32,
            bytes: blend.finish(),
        })
    }
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Read {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("Parse {}: {e}", path.display()))
}

fn require(json: &Value, fields: &[(&str, Value)], component: &str) -> Result<(), String> {
    for (key, expected) in fields {
        if &json[*key] != expected {
            return Err(format!(
                "Invalid Kandinsky ImageSR {component} {key}: got {}, expected {expected}",
                json[*key]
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
}
