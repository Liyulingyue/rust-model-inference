//! Native Astribot S1 observation encoding and prediction decoding.

use super::camera::{read_inline, write_inline, DecodedView, View};
use super::config::{Config, Sampling, MAX_TOKENS};
use super::geometry::GeometryEncoder;
use super::request::{Controls, Encoded, Prediction};
use super::robot::{ActionCodec, Pose};
use super::text::TextEncoder;
use super::video::{EncodedVideo, EncodedVideoMetadata, VideoCodec};
use super::{read_metadata, PredictError};
use crate::compute::ComputePolicy;
use crate::core::thread_pool::ComputePool;
use image::RgbImage;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    path::{Component, Path, PathBuf},
    sync::Arc,
};

const SOURCES: [&str; 3] = ["head_camera", "left_camera", "right_camera"];
const VIDEO_CHANNELS: usize = 48;
const TEXT_WIDTH: usize = 3584;
const GEOMETRY_WIDTH: usize = 1024;
const ACTION_STEPS: usize = 24;
const LATENT_FRAMES: usize = 4;
const MAX_INSTRUCTION_BYTES: usize = 16 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Observation {
    instruction: String,
    cameras: Cameras,
    state: [f32; 25],
    camera_extrinsic: [[f32; 4]; 4],
    #[serde(default)]
    decode_video: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cameras {
    head_camera: String,
    left_camera: String,
    right_camera: String,
}

#[derive(Debug, Serialize)]
pub(super) struct DecodedObservation {
    decoded_action: Vec<Vec<f32>>,
    decoded_valid: Vec<Vec<bool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decoded_video: Option<Vec<DecodedView>>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ComponentPaths {
    bundle: PathBuf,
    wan_vae: PathBuf,
    text_encoder: PathBuf,
    geometry_encoder: PathBuf,
}

impl ComponentPaths {
    fn read(path: &Path) -> Result<Self, String> {
        let name = path
            .file_name()
            .ok_or("Missing world-action component manifest filename")?;
        let base = path
            .parent()
            .ok_or("Missing world-action component manifest directory")?;
        let raw = read_metadata(base, Path::new(name))?;
        let manifest: Self = serde_json::from_str(&raw).map_err(|error| {
            format!("Parse world-action components {}: {error}", path.display())
        })?;
        fn resolve(base: &Path, path: PathBuf) -> Result<PathBuf, String> {
            if path.as_os_str().is_empty() {
                return Err("World-action component paths must be nonempty".into());
            }
            Ok(base.join(path))
        }
        Ok(Self {
            bundle: resolve(base, manifest.bundle)?,
            wan_vae: resolve(base, manifest.wan_vae)?,
            text_encoder: resolve(base, manifest.text_encoder)?,
            geometry_encoder: resolve(base, manifest.geometry_encoder)?,
        })
    }
}

#[derive(Deserialize)]
struct IoContract {
    schema_version: usize,
    model_dim: usize,
    embodiments: Embodiments,
}

#[derive(Deserialize)]
struct Embodiments {
    astribot_s1: S1,
}

#[derive(Deserialize)]
struct S1 {
    runner: String,
    profile: Asset,
    action_stats: Asset,
    wire_state_dim: usize,
    wire_action_dim: usize,
    action_steps: usize,
    prompt_template: String,
    model_action_mask: Vec<bool>,
}

#[derive(Deserialize)]
struct Asset {
    path: String,
    sha256: String,
}

impl Asset {
    fn read<T: DeserializeOwned>(&self, bundle: &Path) -> Result<T, String> {
        // The published Base bundle keeps both files alongside sampling.json.
        let mut parts = Path::new(&self.path).components();
        if !matches!(parts.next(), Some(Component::Normal(_))) || parts.next().is_some() {
            return Err(format!("Invalid Motubrain bundle asset path {}", self.path));
        }
        let raw = read_metadata(bundle, &self.path)?;
        if format!("{:x}", Sha256::digest(raw.as_bytes())) != self.sha256 {
            return Err(format!(
                "Motubrain bundle asset SHA256 mismatch: {}",
                self.path
            ));
        }
        serde_json::from_str(&raw)
            .map_err(|error| format!("Parse Motubrain {}: {error}", self.path))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    views: Vec<View>,
    latent_frames: usize,
    observed_frames: usize,
    action_steps: usize,
    patch_size: usize,
    rope_mode: String,
    geometry_layers: Vec<usize>,
    geometry_size: [usize; 2],
    action: serde_json::Value,
    #[serde(rename = "rwi")]
    _rwi: serde::de::IgnoredAny,
}

struct Contract {
    profile: Profile,
    action: ActionCodec,
    template: String,
}

impl Contract {
    fn read(bundle: &Path, config: &Config, sampling: &Sampling) -> Result<Self, String> {
        let contract: IoContract =
            serde_json::from_value(sampling.io_contract.clone().ok_or(
                "World-action observation requires the released Motubrain Base I/O contract",
            )?)
            .map_err(|error| format!("Parse Motubrain Base I/O contract: {error}"))?;
        let s1 = contract.embodiments.astribot_s1;
        if contract.schema_version != 1
            || contract.model_dim != 55
            || config.action_dim != contract.model_dim
            || config.video_dim != VIDEO_CHANNELS
            || config.text_dim != TEXT_WIDTH
            || config.view_count != SOURCES.len()
            || config.feature_dim != GEOMETRY_WIDTH
            || config.feature_layers != [9, 11, 13, 15, 17, 19, 21, 23]
            || config.null_text_length != MAX_TOKENS
            || s1.runner != "rwi"
            || s1.wire_state_dim != 25
            || s1.wire_action_dim != 25
            || s1.action_steps != ACTION_STEPS
            || s1.prompt_template.matches("{instruction}").count() != 1
        {
            return Err("World-action observation requires the Astribot S1 Base contract".into());
        }
        let profile: Profile = s1.profile.read(bundle)?;
        if profile.views.len() != SOURCES.len()
            || profile
                .views
                .iter()
                .zip(SOURCES)
                .enumerate()
                .any(|(i, (view, name))| view.source != name || view.view_id != i)
            || profile.latent_frames != LATENT_FRAMES
            || profile.observed_frames != 1
            || profile.action_steps != s1.action_steps
            || profile.patch_size != 1
            || profile.rope_mode != "per_view"
            || profile.geometry_layers != [10, 12, 14, 16, 18, 20, 22, 24]
            || profile.geometry_size != [280, 504]
            || profile.action["normalization"].as_str() != Some(s1.action_stats.path.as_str())
        {
            return Err("Motubrain profile does not match the released Astribot S1 graph".into());
        }
        for view in &profile.views {
            view.validate()?;
        }
        let stats = s1.action_stats.read(bundle)?;
        let mut profile = profile;
        let action = ActionCodec::new(
            std::mem::take(&mut profile.action),
            stats,
            s1.model_action_mask,
            s1.action_steps,
        )?;
        Ok(Self {
            profile,
            action,
            template: s1.prompt_template,
        })
    }
}

pub(super) struct ObservationStack {
    contract: Contract,
    text: TextEncoder,
    geometry: GeometryEncoder,
    video: VideoCodec,
    policy: ComputePolicy,
}

pub(super) struct EncodedObservation {
    pose: Pose,
    video: Option<EncodedVideoMetadata>,
}

type CameraInputs = (Vec<Vec<RgbImage>>, Vec<RgbImage>);

impl ObservationStack {
    pub fn open(
        path: &Path,
        config: &Config,
        sampling: &Sampling,
        pool: Arc<ComputePool>,
        policy: ComputePolicy,
    ) -> Result<Self, String> {
        let paths = ComponentPaths::read(path)?;
        let contract = Contract::read(&paths.bundle, config, sampling)?;
        let video = VideoCodec::open(&paths.wan_vae, pool.clone(), policy)
            .map_err(|e| format!("Motubrain video component {}: {e}", paths.wan_vae.display()))?;
        let text = TextEncoder::open(&paths.text_encoder, pool.clone(), policy).map_err(|e| {
            format!(
                "Motubrain text component {}: {e}",
                paths.text_encoder.display()
            )
        })?;
        if text.hidden_size() != config.text_dim {
            return Err(format!(
                "Motubrain text encoder must produce {} features per token",
                config.text_dim
            ));
        }
        let geometry =
            GeometryEncoder::open(&paths.geometry_encoder, pool, policy).map_err(|e| {
                format!(
                    "Motubrain geometry component {}: {e}",
                    paths.geometry_encoder.display()
                )
            })?;
        Ok(Self {
            contract,
            text,
            geometry,
            video,
            policy,
        })
    }

    pub fn check_policy(&self, policy: ComputePolicy) -> Result<(), PredictError> {
        if self.policy == policy {
            Ok(())
        } else {
            Err(PredictError::Input(
                "World-action observation compute policy must match the loaded components".into(),
            ))
        }
    }

    pub fn encode(
        &self,
        observation: Observation,
        config: &Config,
        sampling: &Sampling,
        controls: &Controls,
    ) -> Result<(Encoded, EncodedObservation), PredictError> {
        let profile = &self.contract.profile;
        controls.steps(sampling).map_err(PredictError::Input)?;
        if observation.instruction.trim().is_empty()
            || observation.instruction.len() > MAX_INSTRUCTION_BYTES
        {
            return Err(PredictError::Input(
                "Observation requires a nonempty instruction of up to 16 KiB".into(),
            ));
        }
        let pose = self
            .contract
            .action
            .prepare_pose(observation.state, observation.camera_extrinsic)
            .map_err(PredictError::Input)?;
        let (clips, geometry) =
            prepare_cameras(profile, observation.cameras).map_err(PredictError::Input)?;
        let tokens = clips
            .iter()
            .map(|clip| {
                (clip[0].width() as usize / 16)
                    * (clip[0].height() as usize / 16)
                    * profile.latent_frames
            })
            .sum::<usize>();
        if tokens > MAX_TOKENS {
            return Err(PredictError::Input(
                "Observation exceeds 4096 video tokens".into(),
            ));
        }
        controls
            .validate_noise(tokens, profile.action_steps, config)
            .map_err(PredictError::Input)?;
        let prompt = self
            .contract
            .template
            .replacen("{instruction}", &observation.instruction, 1);
        let (token_ids, text) = self.text.encode(&prompt).map_err(PredictError::Execution)?;
        let view_ids: Vec<_> = profile.views.iter().map(|view| view.view_id).collect();
        let EncodedVideo {
            video,
            positions,
            observed,
            view_ids,
            metadata,
        } = self
            .video
            .encode(&clips, &view_ids, profile.latent_frames)
            .map_err(PredictError::Execution)?;
        let features = self
            .geometry
            .encode(&geometry, &profile.geometry_layers, profile.geometry_size)
            .map_err(PredictError::Execution)?;
        let features_valid = vec![true; features[0].len()];
        let text_valid = vec![true; text.len()];
        let encoded = Encoded {
            video,
            video_positions: positions,
            observed,
            view_ids,
            text,
            text_valid,
            features,
            features_valid,
            action_valid: self.contract.action.valid_mask(),
        };
        #[cfg(feature = "parity-trace")]
        trace_observation_metadata(&encoded, &token_ids);
        #[cfg(not(feature = "parity-trace"))]
        let _ = token_ids;
        let decoded = EncodedObservation {
            pose,
            video: observation.decode_video.then_some(metadata),
        };
        Ok((encoded, decoded))
    }

    pub fn decode(
        &self,
        prediction: &Prediction,
        encoded: EncodedObservation,
    ) -> Result<DecodedObservation, PredictError> {
        let (decoded_action, decoded_valid) = self
            .contract
            .action
            .decode(&prediction.action, &encoded.pose)
            .map_err(PredictError::Execution)?;
        let decoded_video = encoded
            .video
            .map(|metadata| self.decode_video(&prediction.video, &metadata))
            .transpose()
            .map_err(PredictError::Execution)?;
        Ok(DecodedObservation {
            decoded_action,
            decoded_valid,
            decoded_video,
        })
    }

    fn decode_video(
        &self,
        video: &[Vec<f32>],
        metadata: &EncodedVideoMetadata,
    ) -> Result<Vec<DecodedView>, String> {
        self.video
            .decode(video, metadata)?
            .iter()
            .zip(SOURCES)
            .map(|(clip, source)| {
                let (width, height) = clip[0].dimensions();
                let frames = clip.iter().map(write_inline).collect::<Result<_, _>>()?;
                Ok(DecodedView {
                    source: source.into(),
                    width,
                    height,
                    frames,
                })
            })
            .collect()
    }
}

fn prepare_cameras(profile: &Profile, cameras: Cameras) -> Result<CameraInputs, String> {
    let mut clips = Vec::with_capacity(SOURCES.len());
    let mut geometry = Vec::with_capacity(SOURCES.len());
    let frames = [
        cameras.head_camera,
        cameras.left_camera,
        cameras.right_camera,
    ];
    for (view, frame) in profile.views.iter().zip(frames) {
        let raw = read_inline(&frame).map_err(|e| format!("{}: {e}", view.source))?;
        let (video, feature) = view
            .prepare(raw)
            .map_err(|e| format!("{}: {e}", view.source))?;
        clips.push(vec![video]);
        geometry.push(feature);
    }
    Ok((clips, geometry))
}

#[cfg(feature = "parity-trace")]
fn trace_observation_metadata(encoded: &Encoded, token_ids: &[u32]) {
    let Some(path) =
        std::env::var_os("RMI_MOTUBRAIN_OBSERVATION_METADATA").filter(|x| !x.is_empty())
    else {
        return;
    };
    let result = (|| -> std::io::Result<()> {
        let file = std::fs::File::create(path)?;
        let observed_video: Vec<_> = encoded
            .video
            .iter()
            .zip(&encoded.observed)
            .filter_map(|(row, &observed)| observed.then_some(row))
            .collect();
        let mut output = std::io::BufWriter::new(file);
        serde_json::to_writer(
            &mut output,
            &serde_json::json!({
                "video_positions": encoded.video_positions,
                "view_ids": encoded.view_ids,
                "observed": encoded.observed,
                "observed_video": observed_video,
                "action_valid": encoded.action_valid,
                "text_valid": encoded.text_valid,
                "features_valid": encoded.features_valid,
                "text_token_ids": token_ids,
            }),
        )?;
        std::io::Write::flush(&mut output)
    })();
    if let Err(error) = result {
        log::warn!("Motubrain observation parity metadata: {error}");
    }
}
