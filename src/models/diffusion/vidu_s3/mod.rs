pub mod audio;
pub mod media;
pub mod model;
pub mod pipeline;
pub mod rope;
pub mod source;

use std::path::Path;

pub fn matches_directory(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let Ok(config) = std::fs::read_to_string(path.join("dit_int8.json")) else {
        return false;
    };
    matches_config(&config)
}

fn matches_config(config: &str) -> bool {
    let Ok(config) = serde_json::from_str::<serde_json::Value>(config) else {
        return false;
    };
    config
        .get("model_class")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|class| {
            class == "ViduS3AvatarDiTPruned" || class.ends_with(".ViduS3AvatarDiTPruned")
        })
}

pub use pipeline::{validate_prompt, OutputInfo, Request, ViduS3Pipeline, MAX_PROMPT_BYTES};

#[cfg(test)]
mod tests {
    use super::matches_config;

    #[test]
    fn recognizes_the_pruned_avatar_dit_class_exactly() {
        assert!(matches_config(
            r#"{"model_class":"diffsynth.models.vidu_s3_dit.ViduS3AvatarDiTPruned"}"#
        ));
        assert!(!matches_config(
            r#"{"model_class":"diffsynth.models.vidu_s3_dit.ViduS3AvatarDiTPrunedOther"}"#
        ));
        assert!(!matches_config(r#"{"note":"ViduS3AvatarDiTPruned"}"#));
        assert!(!matches_config("not json"));
    }
}
