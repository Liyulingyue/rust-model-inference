//! ABot-World 0.5 Iris causal image-to-video rollout.
mod decoder;
mod dit;
mod fantasy;

use super::dreamx::{text::DreamXTextEncoder, video_vae::Wan22Vae};
use super::fastframes_l::clean_wan_prompt;
use crate::compute::ComputePolicy;
use crate::core::{rng::TorchMt19937, tensor::TensorSource, thread_pool::ComputePool};
use decoder::Decoder;
use dit::{Dit, Forward, Grid};
use image::{imageops::FilterType, DynamicImage, RgbImage};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::Arc};

const ARCH: &str = "abot_world_iris";
const REVISION: &str = "b6476ea74e556817bfa2a2b2496a9aa6dbe4814b";
const SCHEDULE: [f32; 4] = [1., 0.9375, 5. / 6., 0.625];
const CHANNELS: usize = 48;
const FRAMES: usize = 3;
const WINDOW: usize = 21;
pub const REFERENCE_SLOTS: [&str; 5] = ["head", "front", "left", "right", "back"];

pub fn matches_model(source: &dyn TensorSource) -> bool {
    metadata(source, "general.architecture") == Some(ARCH)
}

fn metadata<'a>(source: &'a dyn TensorSource, key: &str) -> Option<&'a str> {
    source.metadata(key).and_then(|v| v.to_string_val())
}

#[derive(Clone, Copy)]
pub struct Options {
    pub width: usize,
    pub height: usize,
    pub blocks: usize,
    pub fps: usize,
    pub seed: u64,
    pub reference_size: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 704,
            blocks: 1,
            fps: 16,
            seed: 42,
            reference_size: 512,
        }
    }
}

impl Options {
    pub fn validate(self) -> Result<(), String> {
        let valid_size = |size| (32usize..=1280).contains(&size) && size.is_multiple_of(32);
        if !valid_size(self.width)
            || !valid_size(self.height)
            || self.width * self.height > 1280 * 704
            || !(32..=512).contains(&self.reference_size)
            || !self.reference_size.is_multiple_of(32)
        {
            return Err("Iris dimensions must be multiples of 32; video is limited to 1280×704 pixels and reference sides to 32..=512".into());
        }
        if !(1..=40).contains(&self.blocks) || !(1..=60).contains(&self.fps) {
            return Err("Iris requires 1..=40 blocks and 1..=60 fps".into());
        }
        Ok(())
    }

    pub fn frame_count(self) -> usize {
        1 + self.blocks * FRAMES * 4
    }

    pub fn noise_count(self) -> usize {
        self.blocks * SCHEDULE.len() * FRAMES * CHANNELS * (self.width / 16) * (self.height / 16)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Change {
    pub block: usize,
    pub keys: Option<String>,
    pub local_prompt: Option<String>,
}

#[derive(Default)]
pub struct Control {
    pub local_prompt: String,
    pub keys: String,
    pub changes: Vec<Change>,
}

impl Control {
    pub fn validate(&self, prompt: &str, options: Options) -> Result<(), String> {
        if prompt.trim().is_empty() || prompt.len() > 65536 || self.local_prompt.len() > 65536 {
            return Err(
                "Iris requires a global prompt and limits each prompt to 65536 bytes".into(),
            );
        }
        key_mask(&self.keys)?;
        let mut seen = [false; 40];
        for change in &self.changes {
            if change.block >= options.blocks || change.block >= seen.len() || seen[change.block] {
                return Err(
                    "Iris control changes require a unique block index within the rollout".into(),
                );
            }
            seen[change.block] = true;
            if let Some(keys) = &change.keys {
                key_mask(keys)?;
            }
            if change
                .local_prompt
                .as_ref()
                .is_some_and(|p| p.len() > 65536)
                || (change.keys.is_none() && change.local_prompt.is_none())
            {
                return Err(
                    "Iris control changes require keys or a local prompt (at most 65536 bytes)"
                        .into(),
                );
            }
        }
        Ok(())
    }
}

fn key_mask(keys: &str) -> Result<u8, String> {
    keys.bytes().try_fold(0, |mask, key| {
        let bit = b"WASDIJKL"
            .iter()
            .position(|&candidate| candidate == key)
            .ok_or("Iris action keys must come from WASDIJKL")?;
        if mask & (1 << bit) != 0 {
            return Err("Iris action keys must not repeat".into());
        }
        Ok(mask | (1 << bit))
    })
}

pub struct Request<'a> {
    pub prompt: &'a str,
    pub control: &'a Control,
    pub first_frame: &'a RgbImage,
    pub references: &'a [Option<RgbImage>; REFERENCE_SLOTS.len()],
    pub options: Options,
    pub noise: Option<&'a [f32]>,
}

pub struct Engine {
    source: Arc<dyn TensorSource>,
    components: Arc<dyn TensorSource>,
    text: DreamXTextEncoder,
    vae: Wan22Vae,
    pool: Arc<ComputePool>,
    fantasy: bool,
}

impl Engine {
    pub fn load(
        source: Arc<dyn TensorSource>,
        components: Arc<dyn TensorSource>,
        threads: usize,
    ) -> Result<Self, String> {
        if !matches_model(source.as_ref())
            || metadata(source.as_ref(), "abot_world_iris.revision") != Some(REVISION)
        {
            return Err("Expected the released ABot-World 0.5 Iris DiT GGUF".into());
        }
        if metadata(components.as_ref(), "general.architecture")
            != Some("abot_world_iris_components")
            || metadata(components.as_ref(), "abot_world_iris.revision") != Some(REVISION)
        {
            return Err(
                "Iris requires its matching Wan2.2 VAE, umT5-XXL and video decoder GGUF (--mmproj)"
                    .into(),
            );
        }
        let config = metadata(source.as_ref(), "abot_world_iris.config")
            .ok_or("Missing Iris checkpoint configuration")?;
        let config: serde_json::Value = serde_json::from_str(config).map_err(|e| e.to_string())?;
        if config
            != serde_json::json!({
                "_class_name":"CausalWanModel", "act_control_in_dim":32, "dim":3072,
                "downscale_factor_control_adapter":16, "eps":1e-6, "ffn_dim":14336, "freq_dim":256,
                "in_dim":48, "local_attn_size":21, "model_type":"ci2v", "num_frame_per_block":3,
                "num_heads":24, "num_layers":30, "out_dim":48, "sink_size":0, "text_len":512,
                "use_relative_rope":true,
            })
        {
            return Err("Iris checkpoint configuration differs from the pinned release".into());
        }
        let pool = Arc::new(ComputePool::new(threads.max(1)));
        Dit::load(source.as_ref(), pool.clone())?;
        let fantasy = match metadata(components.as_ref(), "abot_world_iris.decoder") {
            Some("fantasy") => {
                fantasy::Graph::load(components.as_ref())?;
                true
            }
            None | Some("tae") => {
                Decoder::load(components.as_ref())?;
                false
            }
            Some(other) => return Err(format!("Unknown Iris video decoder {other:?}")),
        };
        let tokenizer = metadata(components.as_ref(), "abot_world_iris.tokenizer_json")
            .ok_or("Missing Iris umT5 tokenizer")?;
        let mut text =
            DreamXTextEncoder::load_wan_component(components.clone(), tokenizer, pool.clone())?;
        // A device that hands back the numbers of an earlier call (TODO-044)
        // makes the whole prompt wrong, and a wrong prompt poisons every
        // rollout that follows. The repair costs nothing on the CPU.
        text.enable_device_check();
        let vae = Wan22Vae::load(components.clone(), pool.clone())?;
        Ok(Self {
            source,
            components,
            text,
            vae,
            pool,
            fantasy,
        })
    }

    pub fn generate(
        &self,
        request: Request<'_>,
        policy: ComputePolicy,
        mut emit: impl FnMut(RgbImage) -> Result<(), String>,
    ) -> Result<(), String> {
        let Request {
            prompt,
            control,
            first_frame,
            references,
            options,
            noise,
        } = request;
        options.validate()?;
        control.validate(prompt, options)?;
        if noise
            .is_some_and(|v| v.len() != options.noise_count() || v.iter().any(|x| !x.is_finite()))
        {
            return Err(format!(
                "Iris shared noise needs {} finite F32 values",
                options.noise_count()
            ));
        }
        let _scope = policy.enter_legacy_scope();
        let dit = Dit::load(self.source.as_ref(), self.pool.clone())?;
        let mut ex = dit.executor(policy)?;
        let fantasy = self
            .fantasy
            .then(|| fantasy::Graph::load(self.components.as_ref()))
            .transpose()?;
        let mut decoder = if let Some(graph) = &fantasy {
            DecodeSession::Fantasy(
                graph,
                graph.executor(policy, self.pool.clone())?,
                Box::default(),
            )
        } else {
            DecodeSession::Tae(Box::new(Decoder::load(self.components.as_ref())?))
        };
        let grid = Grid {
            height: options.height / 32,
            width: options.width / 32,
        };
        let r = options.reference_size;
        let reference_grid = Grid {
            height: r / 32,
            width: r / 32,
        };
        let latent_dims = [CHANNELS, 1, grid.height * 2, grid.width * 2];
        let image = if first_frame.dimensions() == (options.width as u32, options.height as u32) {
            first_frame.clone()
        } else {
            DynamicImage::ImageRgb8(first_frame.clone())
                .resize_to_fill(
                    options.width as u32,
                    options.height as u32,
                    FilterType::CatmullRom,
                )
                .to_rgb8()
        };
        let initial = self.vae.encode_first_frame_untiled(&image)?.into_values();
        trace("iris.first_frame", &latent_dims, &initial);
        let reference_latents = references
            .iter()
            .map(|image| {
                image
                    .as_ref()
                    .map(|image| {
                        let image = image::imageops::resize(
                            image,
                            r as u32,
                            r as u32,
                            FilterType::CatmullRom,
                        );
                        self.vae
                            .encode_first_frame_untiled(&image)
                            .map(|latent| latent.into_values())
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ref_tokens = dit.references(&mut ex, &reference_latents, reference_grid)?;
        let clean_time = dit.time(&mut ex, 0.)?;
        let times = SCHEDULE
            .iter()
            .map(|s| dit.time(&mut ex, 1000. * s))
            .collect::<Result<Vec<_>, _>>()?;
        let global = self.text_row(prompt, 384, "iris.global_ids")?;
        let mut batcher = Noise::new(options, noise);
        let mut cache = dit::cache();
        let changes = control
            .changes
            .iter()
            .map(|c| (c.block, c))
            .collect::<BTreeMap<_, _>>();
        let mut keys = control.keys.as_str();
        let mut local = control.local_prompt.as_str();
        let (mut current_keys, mut current_local) = (None, None);
        let (mut action, mut context) = (Vec::new(), Vec::new());
        let mut decode = |values: &[f32], final_chunk| {
            let hw = [grid.height * 2, grid.width * 2];
            match &mut decoder {
                DecodeSession::Tae(decoder) => {
                    decoder.decode(&self.pool, values, hw[0], hw[1], &mut emit)
                }
                DecodeSession::Fantasy(graph, ex, state) => {
                    graph.decode(ex, state, values, hw, final_chunk, &mut emit)
                }
            }
        };
        for block in 0..options.blocks {
            if let Some(change) = changes.get(&block) {
                keys = change.keys.as_deref().unwrap_or(keys);
                local = change.local_prompt.as_deref().unwrap_or(local);
            }
            if current_keys != Some(keys) {
                action = dit.action(&mut ex, key_mask(keys)?, grid)?;
                current_keys = Some(keys);
            }
            if current_local != Some(local) {
                let mut text = global.clone();
                text.extend(self.text_row(local, 128, "iris.local_ids")?);
                trace("iris.text", &[512, 4096], &text);
                context = dit.context(&mut ex, &text)?;
                current_local = Some(local);
            }
            let input = Forward {
                latents: &initial,
                refs: &ref_tokens,
                grid,
                reference_grid,
                action: &action,
                time: &clean_time,
                clean_time: &clean_time,
                context: &context,
                commit: true,
                output: false,
            };
            if block == 0 {
                dit.forward(&mut ex, &mut cache, input)?;
                decode(&initial, false)?;
            }
            let input = Forward { refs: &[], ..input };
            let shape = [FRAMES, CHANNELS, grid.height * 2, grid.width * 2];
            let mut latents = batcher.next();
            for (step, time) in times.iter().enumerate() {
                trace("iris.step.input", &shape, &latents);
                let flow = dit.forward(
                    &mut ex,
                    &mut cache,
                    Forward {
                        latents: &latents,
                        time,
                        commit: false,
                        output: true,
                        ..input
                    },
                )?;
                trace("iris.step.flow", &shape, &flow);
                let sigma = SCHEDULE[step];
                for (x, y) in latents.iter_mut().zip(flow) {
                    *x = (f64::from(*x) - f64::from(sigma) * f64::from(y)) as f32;
                }
                if let Some(&next) = SCHEDULE.get(step + 1) {
                    for (x, noise) in latents.iter_mut().zip(batcher.next()) {
                        *x = (1. - next) * *x + next * noise;
                    }
                }
            }
            if latents.iter().any(|value| !value.is_finite()) {
                return Err(format!("Iris produced non-finite latents at block {block}"));
            }
            trace("iris.block", &shape, &latents);
            dit.forward(
                &mut ex,
                &mut cache,
                Forward {
                    latents: &latents,
                    ..input
                },
            )?;
            decode(&latents, false)?;
        }
        decode(&[], true)
    }

    fn text_row(&self, prompt: &str, budget: usize, tag: &str) -> Result<Vec<f32>, String> {
        let (ids, text) = self
            .text
            .encode_with_budget(&clean_wan_prompt(prompt), budget)?;
        #[cfg(feature = "parity-trace")]
        crate::parity_trace::report(crate::parity_trace::token_ids(tag, &ids));
        #[cfg(not(feature = "parity-trace"))]
        let _ = (ids, tag);
        Ok(text)
    }
}

enum DecodeSession<'a> {
    Tae(Box<Decoder<'a>>),
    Fantasy(
        &'a fantasy::Graph<'a>,
        crate::compute::linear::LinearExecutor<'a, 'a>,
        Box<fantasy::State>,
    ),
}

struct Noise<'a> {
    len: usize,
    supplied: Option<std::slice::ChunksExact<'a, f32>>,
    rng: TorchMt19937,
}

impl<'a> Noise<'a> {
    fn new(options: Options, supplied: Option<&'a [f32]>) -> Self {
        let len = FRAMES * CHANNELS * (options.height / 16) * (options.width / 16);
        Self {
            len,
            supplied: supplied.map(|v| v.chunks_exact(len)),
            rng: TorchMt19937::new(options.seed),
        }
    }

    fn next(&mut self) -> Vec<f32> {
        if let Some(values) = self.supplied.as_mut() {
            return values.next().unwrap().to_vec();
        }
        let mut values = vec![0.; self.len];
        self.rng.fill_normal(&mut values);
        values
    }
}

fn trace(name: &str, shape: &[usize], values: &[f32]) {
    #[cfg(feature = "parity-trace")]
    if crate::parity_trace::enabled(name) {
        crate::parity_trace::report(crate::parity_trace::checkpoint(name, None, shape, values));
    }
    #[cfg(not(feature = "parity-trace"))]
    let _ = (name, shape, values);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rollout_preserves_the_independent_prefix_and_validates_controls() {
        let options = Options {
            width: 32,
            height: 64,
            blocks: 2,
            ..Options::default()
        };
        assert!(options.validate().is_ok());
        assert_eq!(options.frame_count(), 25);
        assert_eq!(options.noise_count(), 2 * 4 * 3 * 48 * 4 * 2);
        assert_eq!(key_mask("WL").unwrap(), 129);
        assert!(key_mask("WW").is_err());
        assert!(key_mask("Q").is_err());
        let mut control = Control {
            keys: "W".into(),
            ..Control::default()
        };
        control.changes.push(Change {
            block: 1,
            keys: Some("".into()),
            local_prompt: None,
        });
        assert!(control.validate("walk", options).is_ok());
        control.changes.push(Change {
            block: 1,
            keys: Some("A".into()),
            local_prompt: None,
        });
        assert!(control.validate("walk", options).is_err());
    }
}
