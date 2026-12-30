use serde::Deserialize;

pub(super) const MAX_TOKENS: usize = 4096;
pub(super) const MAX_ACTIONS: usize = 256;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub video_dim: usize,
    pub action_dim: usize,
    pub text_dim: usize,
    pub width: usize,
    pub heads: usize,
    pub depth: usize,
    pub ffn_dim: usize,
    pub time_dim: usize,
    pub mask_embedding: bool,
    pub video_rope: [usize; 3],
    pub action_rope: usize,
    pub rope_base: f32,
    pub action_frequency_scale: f32,
    pub bridge_start: usize,
    pub bridge_end: usize,
    pub directional: bool,
    pub view_count: usize,
    pub null_text_length: usize,
    pub feature_dim: usize,
    pub feature_layers: Vec<usize>,
}

impl Config {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let config: Self =
            serde_json::from_str(raw).map_err(|e| format!("Motubrain config: {e}"))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), String> {
        if [
            self.width,
            self.heads,
            self.video_dim,
            self.text_dim,
            self.time_dim,
        ]
        .into_iter()
        .any(|dim| !(1..=4096).contains(&dim))
            || !(1..=256).contains(&self.action_dim)
            || !(1..=64).contains(&self.depth)
            || !(1..=16384).contains(&self.ffn_dim)
            || self.feature_dim > 4096
            || self.view_count > 256
            || self.null_text_length > MAX_TOKENS
            || self.width % self.heads != 0
            || self.time_dim % 2 != 0
        {
            return Err("Invalid Motubrain model dimensions".into());
        }
        if self
            .video_rope
            .iter()
            .chain([&self.action_rope])
            .any(|&dim| dim % 2 != 0 || dim > self.head_width())
            || self.video_rope.iter().sum::<usize>() > self.head_width()
            || !positive(self.rope_base)
            || !positive(self.action_frequency_scale)
        {
            return Err("Invalid Motubrain rotary dimensions or frequencies".into());
        }
        if self.bridge_start >= self.bridge_end || self.bridge_end > self.depth {
            return Err("Invalid Motubrain bridge range".into());
        }
        if (self.feature_dim == 0) != self.feature_layers.is_empty()
            || self
                .feature_layers
                .iter()
                .enumerate()
                .any(|(i, &layer)| layer >= self.depth || self.feature_layers[..i].contains(&layer))
        {
            return Err(
                "Motubrain feature layers must be distinct layers of the transformer".into(),
            );
        }
        Ok(())
    }

    pub fn tensor_count(&self) -> usize {
        // Five biased input/time projections, two norms, optional tables,
        // three streams per block (no final text update), features and heads.
        12 + usize::from(self.view_count != 0)
            + usize::from(self.null_text_length != 0)
            + 24 * self.depth
            - 3
            + 3 * self.feature_layers.len()
            + 8
    }

    pub fn head_width(&self) -> usize {
        self.width / self.heads
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct Sampling {
    solver: String,
    pub steps: usize,
    pub video_shift: f64,
    pub action_shift: f64,
    pub io_contract: Option<serde_json::Value>,
}

impl Sampling {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let sampling: Self =
            serde_json::from_str(raw).map_err(|e| format!("Motubrain sampling: {e}"))?;
        if sampling.solver != "euler" {
            return Err("Motubrain Base requires the Euler sampler".into());
        }
        Self::validate_steps(sampling.steps)?;
        if [sampling.video_shift, sampling.action_shift]
            .iter()
            .any(|&x| !x.is_finite() || x <= 0.0)
        {
            return Err("Motubrain sampling shifts must be positive and finite".into());
        }
        Ok(sampling)
    }

    pub fn validate_steps(steps: usize) -> Result<(), String> {
        if !(1..=128).contains(&steps) {
            return Err("World-action sampling requires 1 to 128 steps".into());
        }
        Ok(())
    }
}

fn positive(x: f32) -> bool {
    x.is_finite() && x > 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: &str = r#"{
        "video_dim":48, "action_dim":55, "text_dim":3584, "width":4096,
        "heads":32,"depth":24,"ffn_dim":10880,"time_dim":256,"mask_embedding":true,
        "video_rope":[32,48,48],"action_rope":32,"rope_base":256,"action_frequency_scale":0.125,
        "bridge_start":6,"bridge_end":24,"directional":true,"view_count":3,"null_text_length":4096,
        "feature_dim":1024,"feature_layers":[9,11,13,15,17,19,21,23]
    }"#;

    #[test]
    fn checks_base_contract_and_invalid_graph_variants() {
        let cfg = Config::parse(BASE).unwrap();
        assert_eq!(cfg.head_width(), 128);
        assert_eq!(cfg.tensor_count(), 619);
        for (old, new) in [
            ("32,48,48", "32,48,50"),
            ("32,48,48", "32,48,18446744073709551615"),
            ("21,23", "21,21"),
            ("\"bridge_end\":24", "\"bridge_end\":6"),
            (
                "\"directional\":true",
                "\"zero_condition_time\":true,\"directional\":true",
            ),
        ] {
            assert!(Config::parse(&BASE.replace(old, new)).is_err());
        }
        assert!(
            Sampling::parse(r#"{"solver":"cm","steps":4,"video_shift":6,"action_shift":1}"#)
                .is_err()
        );
    }
}
