//! ABot-World Iris CLI orchestration; inference is owned by models/.
use crate::app::video_generation::{private_directory, write_frames};
use crate::models::diffusion::abot_world_iris as iris;
use crate::{app::CliOptions, core::tensor::TensorSource};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct IrisInput {
    pub model: Option<String>,
    pub prompt: String,
    pub first_frame: String,
    #[serde(default)]
    references: BTreeMap<String, String>,
    #[serde(default)]
    local_prompt: String,
    #[serde(default)]
    keys: String,
    #[serde(default)]
    changes: Vec<iris::Change>,
    width: Option<usize>,
    height: Option<usize>,
    blocks: Option<usize>,
    fps: Option<usize>,
    seed: Option<u64>,
    reference_size: Option<usize>,
    #[serde(default)]
    pub stream: bool,
}

pub(crate) struct PreparedIrisInput {
    prompt: String,
    control: iris::Control,
    first_frame: image::RgbImage,
    references: [Option<image::RgbImage>; iris::REFERENCE_SLOTS.len()],
    pub options: iris::Options,
}

impl IrisInput {
    pub(super) fn prepare(
        self,
        mut image: impl FnMut(&str) -> Result<image::RgbImage, String>,
    ) -> Result<PreparedIrisInput, String> {
        let defaults = iris::Options::default();
        let options = iris::Options {
            width: self.width.unwrap_or(defaults.width),
            height: self.height.unwrap_or(defaults.height),
            blocks: self.blocks.unwrap_or(defaults.blocks),
            fps: self.fps.unwrap_or(defaults.fps),
            seed: self.seed.unwrap_or(defaults.seed),
            reference_size: self.reference_size.unwrap_or(defaults.reference_size),
        };
        options.validate()?;
        let control = iris::Control {
            local_prompt: self.local_prompt,
            keys: self.keys,
            changes: self.changes,
        };
        control.validate(&self.prompt, options)?;
        let mut references = std::array::from_fn(|_| None);
        for (key, value) in self.references {
            let index = iris::REFERENCE_SLOTS
                .iter()
                .position(|&slot| slot == key)
                .ok_or_else(|| format!("Unknown Iris reference slot {key:?}"))?;
            references[index] = Some(image(&value).map_err(|error| format!("{key}: {error}"))?);
        }
        Ok(PreparedIrisInput {
            prompt: self.prompt,
            control,
            first_frame: image(&self.first_frame)
                .map_err(|error| format!("first_frame: {error}"))?,
            references,
            options,
        })
    }
}

impl PreparedIrisInput {
    pub(super) fn request<'a>(&'a self, noise: Option<&'a [f32]>) -> iris::Request<'a> {
        iris::Request {
            prompt: &self.prompt,
            control: &self.control,
            first_frame: &self.first_frame,
            references: &self.references,
            options: self.options,
            noise,
        }
    }
}

pub(crate) fn validate_iris_flags(cli: &CliOptions, server: bool) -> Result<(), String> {
    for flag in &cli.supplied_flags {
        let supported = matches!(
            flag.as_str(),
            "--model" | "--mmproj" | "--threads" | "--compute" | "--gpu"
        ) || (server && flag == "--serve")
            || (!server
                && matches!(
                    flag.as_str(),
                    "--video-request" | "--out" | "--noise" | "--overwrite"
                ));
        if !supported {
            return Err(format!("Iris does not support {flag}"));
        }
    }
    if cli.mmproj.is_none() {
        return Err(
            "Iris requires --mmproj with its Wan2.2 VAE, umT5-XXL and video decoder bundle".into(),
        );
    }
    Ok(())
}

pub(crate) fn load_iris(
    cli: &CliOptions,
    source: Arc<dyn TensorSource>,
    threads: usize,
) -> Result<iris::Engine, String> {
    use crate::format::ggufrs::{open_model_source, ComponentRole};
    let components = cli.mmproj.as_deref().ok_or("Iris requires --mmproj")?;
    let components = open_model_source(components, ComponentRole::Mmproj)
        .map_err(|error| format!("Open Iris components: {error}"))?;
    iris::Engine::load(source, Arc::from(components), threads)
}

pub(crate) fn iris_image(bytes: &[u8]) -> Result<image::RgbImage, String> {
    if bytes.len() > 8 * 1024 * 1024 {
        return Err("Iris image exceeds 8 MiB".into());
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| error.to_string())?;
    if !matches!(
        reader.format(),
        Some(image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP)
    ) {
        return Err("Iris expects a PNG, JPEG or WebP image".into());
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(72 * 1024 * 1024);
    reader.limits(limits);
    reader
        .decode()
        .map(|image| image.to_rgb8())
        .map_err(|error| error.to_string())
}

pub fn run_iris_cli(
    source: Arc<dyn TensorSource>,
    cli: &CliOptions,
    threads: usize,
) -> Result<(), String> {
    if !iris::matches_model(source.as_ref()) {
        return Err("--video-request requires an Iris GGUF".into());
    }
    validate_iris_flags(cli, false)?;
    let path = cli
        .video_request
        .as_deref()
        .ok_or("Iris requires --video-request")?;
    let out = cli.out.as_deref().ok_or("Iris requires --out video.mp4")?;
    if out.extension().and_then(|s| s.to_str()) != Some("mp4") {
        return Err("Iris --out must end in .mp4".into());
    }
    if !cli.overwrite && out.exists() {
        return Err(format!("output already exists: {}", out.display()));
    }
    let reader: Box<dyn Read> = if path == Path::new("-") {
        Box::new(std::io::stdin().lock())
    } else {
        Box::new(std::fs::File::open(path).map_err(|error| error.to_string())?)
    };
    const MAX_REQUEST: usize = 4 * 1024 * 1024;
    let mut bytes = Vec::new();
    reader
        .take(MAX_REQUEST as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("Read Iris video request: {error}"))?;
    if bytes.len() > MAX_REQUEST {
        return Err("Iris video request exceeds 4 MiB".into());
    }
    let input: IrisInput = serde_json::from_slice(&bytes)
        .map_err(|error| format!("Invalid Iris video request: {error}"))?;
    if input.model.is_some() || input.stream {
        return Err("The Iris CLI takes --model and writes frames directly to --out; omit model and stream in JSON".into());
    }
    let input = input.prepare(|path| {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .map_err(|error| format!("{path}: {error}"))?
            .take(8 * 1024 * 1024 + 1)
            .read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        iris_image(&bytes)
    })?;
    let noise = cli
        .noise
        .as_deref()
        .map(|path| {
            let expected = input.options.noise_count() as u64 * 4;
            if std::fs::metadata(path)
                .map_err(|error| error.to_string())?
                .len()
                != expected
            {
                return Err(format!("Iris shared noise must contain {expected} bytes"));
            }
            crate::app::read_f32_file(path)
        })
        .transpose()?;
    crate::models::diffusion::dreamx::media::require_ffmpeg()?;
    let engine = load_iris(cli, source, threads)?;
    let o = input.options;
    write_frames(out, cli.overwrite, o.width, o.height, o.fps, |writer| {
        engine.generate(
            input.request(noise.as_deref()),
            cli.compute_policy(),
            |frame| writer.write_frame(&frame),
        )
    })?;
    println!(
        "{}",
        serde_json::json!({"path":out,"width":o.width,"height":o.height,"frames":o.frame_count(),"fps":o.fps})
    );
    Ok(())
}

pub(crate) fn encode_iris(
    engine: &iris::Engine,
    input: &PreparedIrisInput,
    policy: crate::compute::ComputePolicy,
) -> Result<Vec<u8>, String> {
    let dir = private_directory(&std::env::temp_dir())?;
    let path = dir.0.join("video.mp4");
    let o = input.options;
    write_frames(&path, false, o.width, o.height, o.fps, |writer| {
        engine.generate(input.request(None), policy, |frame| {
            writer.write_frame(&frame)
        })
    })?;
    read_mp4(&path)
}

fn read_mp4(path: &Path) -> Result<Vec<u8>, String> {
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > 128 * 1024 * 1024 {
        return Err("encoded video exceeds 128 MiB".into());
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iris_rejects_unknown_reference_slots_and_control_changes() {
        let input: IrisInput = serde_json::from_str(
            r#"{"prompt":"scene","first_frame":"img","references":{"floor":"image"}}"#,
        )
        .unwrap();
        assert!(input.prepare(|_| Ok(image::RgbImage::new(32, 32))).is_err());
    }
}
