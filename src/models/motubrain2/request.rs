use super::config::{Config, Sampling, MAX_ACTIONS, MAX_TOKENS};
use crate::core::rng::TorchMt19937;
use serde::{Deserialize, Serialize};

/// One pre-encoded example in the ordered token layout of the Base checkpoint.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    video: Vec<Vec<f32>>,
    video_positions: Vec<[u32; 3]>,
    observed: Vec<bool>,
    #[serde(default)]
    view_ids: Vec<usize>,
    text: Vec<Vec<f32>>,
    text_valid: Vec<bool>,
    #[serde(default)]
    features: Vec<Vec<Vec<f32>>>,
    #[serde(default)]
    features_valid: Vec<bool>,
    action_valid: Vec<Vec<bool>>,
    video_noise: Option<Vec<Vec<f32>>>,
    action_noise: Option<Vec<Vec<f32>>>,
    seed: Option<u64>,
    steps: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct Prediction {
    pub video: Vec<Vec<f32>>,
    pub action: Vec<Vec<f32>>,
}

pub(super) struct Input {
    pub video: Vec<f32>,
    pub positions: Vec<[u32; 3]>,
    pub observed: Vec<bool>,
    pub views: Vec<usize>,
    pub text: Vec<f32>,
    pub null_text: bool,
    pub features: Vec<Vec<f32>>,
    pub action_valid: Vec<bool>,
    pub video_noise: Vec<f32>,
    pub action_noise: Vec<f32>,
    pub steps: usize,
}

fn rows(values: &[Vec<f32>], width: usize, name: &str) -> Result<(), String> {
    if values
        .iter()
        .any(|row| row.len() != width || row.iter().any(|x| !x.is_finite()))
    {
        return Err(format!("{name} needs rows of {width} finite values"));
    }
    Ok(())
}

impl Request {
    pub(super) fn prepare(self, cfg: &Config, sampling: &Sampling) -> Result<Input, String> {
        let nv = self.video.len();
        let na = self.action_valid.len();
        let steps = self.steps.unwrap_or(sampling.steps);
        Sampling::validate_steps(steps)?;
        if !(1..=MAX_TOKENS).contains(&nv)
            || self.observed.len() != nv
            || self.video_positions.len() != nv
            || self
                .video_positions
                .iter()
                .flatten()
                .any(|&x| x > (1 << 24))
        {
            return Err(
                "Expected 1 to 4096 video tokens with matching observed and video_positions arrays"
                    .into(),
            );
        }
        if (cfg.view_count != 0 && self.view_ids.len() != nv)
            || (cfg.view_count == 0 && !self.view_ids.is_empty())
            || self.view_ids.iter().any(|&id| id >= cfg.view_count)
        {
            return Err("view_ids must contain one valid camera ID per video token".into());
        }
        if !(1..=MAX_ACTIONS).contains(&na)
            || self
                .action_valid
                .iter()
                .any(|row| row.len() != cfg.action_dim)
        {
            return Err(format!(
                "action_valid needs 1 to {MAX_ACTIONS} rows of {} booleans",
                cfg.action_dim
            ));
        }
        if self.text.len() > MAX_TOKENS || self.text.len() != self.text_valid.len() {
            return Err("text needs at most 4096 tokens and one text_valid bit per token".into());
        }
        if self.features.len() != cfg.feature_layers.len()
            || self.features_valid.len() > MAX_TOKENS
            || (cfg.feature_layers.is_empty() && !self.features_valid.is_empty())
            || self
                .features
                .iter()
                .any(|layer| layer.len() != self.features_valid.len())
        {
            return Err(format!("features needs {} layer arrays with up to 4096 rows and a shared features_valid mask", cfg.feature_layers.len()));
        }
        rows(&self.video, cfg.video_dim, "video")?;
        rows(&self.text, cfg.text_dim, "text")?;
        for layer in &self.features {
            rows(layer, cfg.feature_dim, "features")?;
        }
        let (video_noise, action_noise) = match (self.video_noise, self.action_noise) {
            (Some(video), Some(action)) if self.seed.is_none() => {
                if video.len() != nv || action.len() != na {
                    return Err("Noise row counts must match video and action_valid".into());
                }
                rows(&video, cfg.video_dim, "video_noise")?;
                rows(&action, cfg.action_dim, "action_noise")?;
                (
                    video.into_iter().flatten().collect(),
                    action.into_iter().flatten().collect(),
                )
            }
            (None, None) => {
                let mut generator = TorchMt19937::new(self.seed.unwrap_or(0));
                let mut by_camera = vec![Vec::new(); cfg.view_count.max(1)];
                let mut cameras = Vec::new();
                for row in 0..nv {
                    let camera = self.view_ids.get(row).copied().unwrap_or_default();
                    if by_camera[camera].is_empty() {
                        cameras.push(camera);
                    }
                    by_camera[camera].push(row);
                }
                let mut video = vec![0.0; nv * cfg.video_dim];
                for camera in cameras {
                    fill_noise(
                        &mut generator,
                        &mut video,
                        cfg.video_dim,
                        &by_camera[camera],
                    );
                }
                let mut action = vec![0.0; na * cfg.action_dim];
                fill_noise(
                    &mut generator,
                    &mut action,
                    cfg.action_dim,
                    &(0..na).collect::<Vec<_>>(),
                );
                (video, action)
            }
            _ => return Err("Supply both noise arrays or use seed".into()),
        };
        Ok(Input {
            video: self.video.into_iter().flatten().collect(),
            positions: self.video_positions,
            observed: self.observed,
            views: self.view_ids,
            // A masked row is never a key and the text stream has no output head.
            null_text: self.text.is_empty() && cfg.null_text_length != 0,
            text: compact(self.text, &self.text_valid),
            features: self
                .features
                .into_iter()
                .map(|v| compact(v, &self.features_valid))
                .collect(),
            action_valid: self.action_valid.into_iter().flatten().collect(),
            video_noise,
            action_noise,
            steps,
        })
    }
}

fn compact(rows: Vec<Vec<f32>>, mask: &[bool]) -> Vec<f32> {
    rows.into_iter()
        .zip(mask)
        .filter(|(_, keep)| **keep)
        .flat_map(|(row, _)| row)
        .collect()
}

fn fill_noise(generator: &mut TorchMt19937, output: &mut [f32], width: usize, rows: &[usize]) {
    let mut channel_first = vec![0.0; width * rows.len()];
    generator.fill_normal_torch_cpu(&mut channel_first);
    for (channel, values) in channel_first.chunks_exact(rows.len()).enumerate() {
        for (&row, &value) in rows.iter().zip(values) {
            output[row * width + channel] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allows_zero_feature_tokens_but_checks_layer_inventory() {
        let mut config = Config::parse(
            r#"{
                "video_dim":2,"action_dim":1,"text_dim":2,"width":8,"heads":2,
                "depth":2,"ffn_dim":16,"time_dim":4,"mask_embedding":true,
                "video_rope":[2,2,0],"action_rope":2,"rope_base":256,
                "action_frequency_scale":0.125,"bridge_start":0,"bridge_end":2,
                "directional":true,"view_count":0,"null_text_length":0,
                "feature_dim":2,"feature_layers":[0,1]
            }"#,
        )
        .unwrap();
        let sampling =
            Sampling::parse(r#"{"solver":"euler","steps":2,"video_shift":6,"action_shift":1}"#)
                .unwrap();
        let prepare = |cfg: &Config, features, mask| {
            let request = serde_json::from_value::<Request>(serde_json::json!({
                "video": [[1, 2]], "video_positions": [[0, 0, 0]], "observed": [true],
                "text": [], "text_valid": [], "action_valid": [[true]],
                "features": features, "features_valid": mask,
            }))
            .unwrap();
            request.prepare(cfg, &sampling)
        };
        use serde_json::json;
        let input = prepare(&config, json!([[], []]), json!([])).unwrap();
        assert_eq!(input.features, vec![Vec::<f32>::new(); 2]);
        assert!(prepare(&config, json!([[]]), json!([])).is_err());
        assert!(prepare(&config, json!([[], []]), json!([true])).is_err());
        config.feature_layers.clear();
        assert!(prepare(&config, json!([]), json!([false])).is_err());
    }
}
