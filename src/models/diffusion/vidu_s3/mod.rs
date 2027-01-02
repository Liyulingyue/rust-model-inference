pub mod audio;
pub mod media;
pub mod model;
pub mod pipeline;
pub mod rope;
pub mod source;

use std::path::Path;

pub fn matches_directory(path: &Path) -> bool {
    path.is_dir()
        && std::fs::read_to_string(path.join("dit_int8.json"))
            .ok()
            .is_some_and(|config| config.contains("ViduS3AvatarDiTPruned"))
}

pub use pipeline::{OutputInfo, Request, ViduS3Pipeline, MAX_PROMPT_BYTES};
