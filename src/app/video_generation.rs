//! Video transport and CLI orchestration; inference is owned by models/.
use crate::{
    app::CliOptions,
    core::tensor::TensorSource,
    models::diffusion::{
        dreamx::media::FfmpegVideoWriter,
        video_generation::{Engine, Kind, Options, Sampling, Video, MAX_PROMPT_BYTES},
    },
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// CLI and HTTP each load the engine once, even when serving multiple requests.
pub(super) fn load_engine(
    kind: Kind,
    cli: &CliOptions,
    source: Arc<dyn TensorSource>,
    threads: usize,
) -> Result<Engine, String> {
    if let Some(message) = kind.compute_notice(cli.compute_policy()) {
        eprintln!("{message}");
    }
    Engine::load(kind, source, threads)
}

pub(super) fn options(kind: Kind, cli: &CliOptions, server: bool) -> Result<Options, String> {
    for flag in &cli.supplied_flags {
        let supported = matches!(
            flag.as_str(),
            "--model"
                | "--width"
                | "--height"
                | "--video-frames"
                | "--fps"
                | "--seed"
                | "--threads"
                | "--compute"
                | "--gpu"
        ) || (!server
            && matches!(
                flag.as_str(),
                "--prompt" | "--out" | "--noise" | "--overwrite"
            ))
            || (server && flag == "--serve")
            || (kind.accepts_sampling_controls()
                && matches!(
                    flag.as_str(),
                    "--steps" | "--cfg" | "--negative-prompt" | "--video-solver" | "--video-shift"
                ));
        if !supported {
            return Err(format!("video model does not support {flag}"));
        }
    }
    if server && (cli.prompt.is_some() || cli.out.is_some() || cli.noise.is_some() || cli.overwrite)
    {
        return Err("HTTP video generation accepts prompts per request; --prompt/--out/--noise/--overwrite are CLI-only".into());
    }
    let mut options = kind.defaults();
    options.width = cli.width.unwrap_or(options.width);
    options.height = cli.height.unwrap_or(options.height);
    options.frames = cli.astronex_frames.unwrap_or(options.frames);
    options.fps = cli.fps.unwrap_or(options.fps);
    if let Some(seed) = cli.seed {
        options.seed = u64::try_from(seed).map_err(|_| "video --seed must be non-negative")?;
    }
    options.sampling = Sampling {
        steps: cli.steps,
        guidance: cli.cfg,
        shift: cli.video_shift,
        solver: cli.video_solver.as_deref().map(str::parse).transpose()?,
        negative_prompt: cli.negative_prompt.clone(),
    };
    options.validate()?;
    Ok(options)
}

pub fn run_cli(
    kind: Kind,
    source: Arc<dyn TensorSource>,
    cli: &CliOptions,
    threads: usize,
) -> Result<(), String> {
    let options = options(kind, cli, false)?;
    cli.validate_compute_mode()?;
    let prompt = cli
        .prompt
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or("video generation requires --prompt")?;
    let out = cli
        .out
        .as_deref()
        .ok_or("video generation requires --out video.mp4")?;
    if out.extension().and_then(|s| s.to_str()) != Some("mp4") {
        return Err("video --out must end in .mp4".into());
    }
    if !cli.overwrite && out.exists() {
        return Err(format!("output already exists: {}", out.display()));
    }
    if prompt.len() > MAX_PROMPT_BYTES {
        return Err("video prompt exceeds 64 KiB".into());
    }
    if let Some(path) = cli.noise.as_deref() {
        let expected = kind.noise_value_count(source.as_ref(), &options) * 4;
        if std::fs::metadata(path).map_err(|e| e.to_string())?.len() != expected as u64 {
            return Err(format!("shared noise must contain {expected} bytes"));
        }
    }
    let noise = cli
        .noise
        .as_deref()
        .map(crate::app::read_f32_file)
        .transpose()?;
    // ffmpeg writes the video. Check it here, before the weight load and
    // the diffusion rollout, so a machine without it fails at the start of
    // the run rather than after the whole pipeline (same rule the Astronex
    // and DreamX video paths apply).
    crate::models::diffusion::dreamx::media::require_ffmpeg()?;
    let _scope = cli.compute_policy().configure_cli()?;
    let video = load_engine(kind, cli, source, threads)?.generate(
        prompt,
        &options,
        cli.compute_policy(),
        noise.as_deref(),
    )?;
    write_mp4(&video, out, cli.overwrite)?;
    println!(
        "{}",
        serde_json::json!({"path":out,"width":video.width,"height":video.height,"frames":video.frames,"fps":video.fps})
    );
    Ok(())
}

pub(super) fn write_mp4(video: &Video, path: &Path, overwrite: bool) -> Result<(), String> {
    write_frames(
        path,
        overwrite,
        video.width,
        video.height,
        video.fps,
        |writer| {
            for frame in video.rgb.chunks_exact(video.width * video.height * 3) {
                let image = image::RgbImage::from_raw(
                    video.width as u32,
                    video.height as u32,
                    frame.to_vec(),
                )
                .ok_or("invalid video RGB frame")?;
                writer.write_frame(&image)?;
            }
            Ok(())
        },
    )
}

pub(super) fn write_frames(
    path: &Path,
    overwrite: bool,
    width: usize,
    height: usize,
    fps: usize,
    generate: impl FnOnce(&mut FfmpegVideoWriter) -> Result<(), String>,
) -> Result<(), String> {
    if !overwrite && path.exists() {
        return Err(format!("output already exists: {}", path.display()));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let directory = private_directory(parent)?;
    let temporary = directory.0.join("video.mp4");
    let mut writer =
        FfmpegVideoWriter::create(&temporary, width as u32, height as u32, fps as u32, false)?;
    generate(&mut writer)?;
    writer.finish()?;
    if overwrite {
        std::fs::rename(&temporary, path)
    } else {
        std::fs::hard_link(&temporary, path)
    }
    .map_err(|e| format!("publish video {}: {e}", path.display()))
}

pub(super) struct PrivateDirectory(pub(super) PathBuf);
impl Drop for PrivateDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(super) fn private_directory(parent: &Path) -> Result<PrivateDirectory, String> {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    let path = parent.join(format!(
        "rmi-video-{}-{:016x}",
        std::process::id(),
        rand::random::<u64>()
    ));
    builder
        .create(&path)
        .map_err(|e| format!("create private video directory: {e}"))?;
    Ok(PrivateDirectory(path))
}

pub(super) fn encode_mp4(video: &Video) -> Result<Vec<u8>, String> {
    let dir = private_directory(&std::env::temp_dir())?;
    let path = dir.0.join("video.mp4");
    write_mp4(video, &path, false)?;
    read_mp4(&path)
}

pub(super) fn read_mp4(path: &Path) -> Result<Vec<u8>, String> {
    if std::fs::metadata(path).map_err(|e| e.to_string())?.len() > 128 * 1024 * 1024 {
        return Err("encoded video exceeds 128 MiB".into());
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_video_only_flags_and_server_cli_boundaries() {
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "rust-model-inference".to_owned(),
                "--model".to_owned(),
                "ff.gguf".to_owned(),
            ];
            args.extend(extra.iter().map(|s| s.to_string()));
            crate::app::parse_cli_options(&args).unwrap()
        };
        assert!(options(
            Kind::FastFrames,
            &parse(&["--video-frames", "5", "--width", "16", "--height", "16"]),
            false
        )
        .is_ok());
        for flags in [
            &["--steps", "1"][..],
            &["--kv-cache", "f16"][..],
            &["--embedding"][..],
            &["--seed", "-1"][..],
        ] {
            assert!(options(Kind::FastFrames, &parse(flags), false).is_err());
        }
        assert!(options(Kind::FastFrames, &parse(&["--prompt", "hello"]), true).is_err());
    }
}
