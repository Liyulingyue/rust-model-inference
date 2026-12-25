//! CLI and HTTP transport for joint video and soundtrack generation.
use super::{
    video_generation::{private_directory, write_frames},
    CliOptions,
};
use crate::{
    core::tensor::TensorSource,
    models::diffusion::{
        dreamx::media::require_ffmpeg,
        minimax_h3::{
            resample_reference, Engine, Frames, Kind, Options, Output, Reference, Variant,
        },
    },
};
use base64::Engine as _;
use serde::Deserialize;
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::Arc,
};

const MAX_MEDIA: usize = 64 * 1024 * 1024;
pub(super) const MAX_JSON: usize = 96 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    kind: Kind,
    path: Option<PathBuf>,
    data: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub model: Option<String>,
    pub prompt: String,
    width: Option<usize>,
    height: Option<usize>,
    frames: Option<usize>,
    #[serde(default)]
    allow_short_video: bool,
    fps: Option<usize>,
    steps: Option<usize>,
    seed: Option<u64>,
    flow_shift: Option<f64>,
    audio_flow_shift: Option<f64>,
    reference_image_short_edge: Option<usize>,
    canvas_short_edge: Option<usize>,
    #[serde(default)]
    references: Vec<Input>,
}

pub(super) fn defaults(cli: &CliOptions, server: bool) -> Result<Options, String> {
    let json = cli.video_request.is_some();
    for flag in &cli.supplied_flags {
        let supported = matches!(
            flag.as_str(),
            "--model" | "--threads" | "--compute" | "--gpu"
        ) || (!json
            && matches!(
                flag.as_str(),
                "--width" | "--height" | "--fps" | "--steps" | "--video-frames" | "--seed"
            ))
            || (server && flag == "--serve")
            || (!server
                && (matches!(flag.as_str(), "--out" | "--overwrite" | "--video-request")
                    || (!json
                        && matches!(
                            flag.as_str(),
                            "--image" | "--reference" | "--prompt" | "--allow-short-video"
                        ))));
        if !supported {
            return Err(format!("unsupported joint video generation option {flag}"));
        }
    }
    if cli.fps.is_some_and(|fps| fps != 24) {
        return Err("H3 fps is fixed at 24".into());
    }
    let defaults = Options::default();
    let opts = Options {
        width: cli.width,
        height: cli.height,
        frames: cli.astronex_frames.unwrap_or(defaults.frames),
        allow_short_video: cli
            .supplied_flags
            .iter()
            .any(|flag| flag == "--allow-short-video"),
        steps: cli.steps.unwrap_or(defaults.steps),
        seed: cli
            .seed
            .map(u64::try_from)
            .transpose()
            .map_err(|_| "H3 seed must be non-negative")?
            .unwrap_or(defaults.seed),
        ..defaults
    };
    opts.validate()?;
    Ok(opts)
}

impl Request {
    pub fn validate(
        &self,
        default: &Options,
        variant: Variant,
        http: bool,
    ) -> Result<Options, String> {
        Options::validate_prompt(&self.prompt)?;
        if self.fps.is_some_and(|fps| fps != 24) {
            return Err("H3 fps is fixed at 24".into());
        }
        if self.width.is_some() != self.height.is_some() {
            return Err("specify width and height together".into());
        }
        let options = Options {
            width: self.width.or(default.width),
            height: self.height.or(default.height),
            frames: self.frames.unwrap_or(default.frames),
            allow_short_video: self.allow_short_video || default.allow_short_video,
            steps: self.steps.unwrap_or(default.steps),
            seed: self.seed.unwrap_or(default.seed),
            flow_shift: self.flow_shift.unwrap_or(default.flow_shift),
            audio_flow_shift: self.audio_flow_shift.unwrap_or(default.audio_flow_shift),
            reference_image_short_edge: self
                .reference_image_short_edge
                .unwrap_or(default.reference_image_short_edge),
            canvas_short_edge: self.canvas_short_edge.unwrap_or(default.canvas_short_edge),
        };
        options.validate()?;
        variant.validate_kinds(&self.references.iter().map(|r| r.kind).collect::<Vec<_>>())?;
        for r in &self.references {
            if http && r.path.is_some() {
                return Err("HTTP references require base64 data, local paths are disabled".into());
            }
            if r.data.is_some() == r.path.is_some() {
                return Err("specify exactly one of path or data for each reference".into());
            }
        }
        Ok(options)
    }

    pub fn decode(self, options: &Options) -> Result<(String, Vec<Reference>), String> {
        let mut refs = Vec::new();
        let mut budget = MAX_MEDIA;
        for input in self.references {
            let bytes = if let Some(path) = input.path {
                bounded(
                    File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?,
                    budget,
                )?
            } else {
                base64::engine::general_purpose::STANDARD
                    .decode(input.data.ok_or("missing reference data")?)
                    .map_err(|_| "invalid base64 reference data")?
            };
            budget = budget
                .checked_sub(bytes.len())
                .ok_or("reference media exceeds 64 MiB")?;
            refs.push(decode(input.kind, &bytes, options)?);
        }
        Ok((self.prompt, refs))
    }
}

fn bounded(reader: impl Read, max: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    reader
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > max {
        return Err("video request or media exceeds size limit".into());
    }
    Ok(bytes)
}

fn still(bytes: &[u8]) -> Result<Frames, String> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| e.to_string())?;
    if !matches!(
        reader.format(),
        Some(image::ImageFormat::Png | image::ImageFormat::WebP | image::ImageFormat::Jpeg)
    ) {
        return Err("expected PNG, JPEG or WebP reference".into());
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let image = reader
        .decode()
        .map_err(|_| "invalid or oversized reference image")?
        .to_rgb8();
    Ok(Frames {
        width: image.width() as usize,
        height: image.height() as usize,
        rgb: image.into_raw(),
    })
}

// Pass a seekable descriptor, never an upload-controlled URL or playlist.
// The format and protocol allowlists apply to the probe and both decoders.
fn media_command<T: Send>(
    path: &Path,
    program: &str,
    args: &[&str],
    read: impl FnOnce(std::process::ChildStdout) -> Result<T, String> + Send,
) -> Result<T, String> {
    let mut command = Command::new(program);
    if program == "ffmpeg" {
        // stdin is the media descriptor. Do not consume it as keyboard input.
        command.arg("-nostdin");
    }
    let mut child = command
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "fd",
            "-format_whitelist",
            "mov,matroska,webm,mp3,wav,flac,ogg,aac",
        ])
        .args(args)
        .stdin(File::open(path).map_err(|e| e.to_string())?)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("start {program}: {e}"))?;
    // A compressed file can exhaust the single generation slot even if its
    // output never reaches the byte limit. Reap the decoder on all paths.
    let stdout = child.stdout.take().unwrap();
    std::thread::scope(|scope| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        scope.spawn(move || {
            let _ = sender.send(read(stdout));
        });
        let data = receiver
            .recv_timeout(std::time::Duration::from_secs(300))
            .map_err(|e| format!("reading {program} output: {e}"))
            .and_then(|result| result);
        if data.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        let data = data?;
        if !status.success() {
            return Err(format!("{program} could not decode reference media"));
        }
        Ok(data)
    })
}

// Read at most one full-resolution frame at a time. Only the resized RGB
// sequence needs to survive until both the vision encoder and VAE have run.
fn read_video(
    mut stream: impl Read,
    source: (usize, usize),
    canvas: (usize, usize),
    limit: usize,
) -> Result<Frames, String> {
    let (width, height) = canvas;
    let mut rgb = Vec::new();
    for _ in 0..limit {
        let mut frame = Frames {
            width: source.0,
            height: source.1,
            rgb: vec![0; source.0 * source.1 * 3],
        };
        if stream
            .read(&mut frame.rgb[..1])
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        stream
            .read_exact(&mut frame.rgb[1..])
            .map_err(|_| "incomplete reference video frame")?;
        frame.resize_video(width, height)?;
        rgb.extend(frame.rgb);
    }
    if rgb.len() < 13 * height * width * 3 {
        return Err("reference video needs at least 13 complete frames at 24 fps".into());
    }
    Ok(Frames { width, height, rgb })
}

#[derive(Deserialize)]
struct Stream {
    codec_type: String,
    width: Option<usize>,
    height: Option<usize>,
    channels: Option<usize>,
    sample_rate: Option<String>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
}

impl Stream {
    fn video_filter(&self) -> Result<String, String> {
        // The reference maps frame i to round_half_up(i * 24 / fps).
        // Rebuild that clock before resampling. Rounded container timestamps
        // (e.g. 1 ms in Matroska) can otherwise select a neighbouring frame.
        let rate = |value: &str| {
            let (num, den) = value.split_once('/')?;
            let (num, den) = (num.parse::<i32>().ok()?, den.parse::<i32>().ok()?);
            (num > 0 && den > 0).then_some((num, den))
        };
        let (num, den) = self
            .avg_frame_rate
            .as_deref()
            .and_then(rate)
            .or_else(|| self.r_frame_rate.as_deref().and_then(rate))
            .ok_or("missing reference video frame rate")?;
        Ok(format!("settb={den}/{num},setpts=N,fps=24"))
    }
}
#[derive(Deserialize)]
struct Probe {
    streams: Vec<Stream>,
}

fn decode(kind: Kind, bytes: &[u8], options: &Options) -> Result<Reference, String> {
    let mut r = Reference {
        kind,
        frames: None,
        pcm: Vec::new(),
    };
    if !matches!(kind, Kind::Video | Kind::Audio) {
        r.frames = Some(still(bytes)?);
        return Ok(r);
    }
    let dir = private_directory(&std::env::temp_dir())?;
    let input = dir.0.join("input");
    std::fs::write(&input, bytes).map_err(|e| e.to_string())?;
    let probe = media_command(
        &input,
        "ffprobe",
        &[
            "-show_entries",
            "stream=codec_type,width,height,channels,sample_rate,avg_frame_rate,r_frame_rate",
            "-of",
            "json",
            "-i",
            "fd:",
        ],
        |input| bounded(input, 64 * 1024),
    )?;
    let probe: Probe =
        serde_json::from_slice(&probe).map_err(|_| "invalid reference stream metadata")?;
    let frames = options.aligned_frames();
    if kind == Kind::Video {
        let stream = probe
            .streams
            .iter()
            .find(|s| s.codec_type == "video")
            .ok_or("missing video stream")?;
        let (w, h) = (stream.width.unwrap_or(0), stream.height.unwrap_or(0));
        if w.max(h) > 8192 {
            return Err("oversized reference video".into());
        }
        let (width, height) = options.video_canvas(w, h)?;
        let filter = stream.video_filter()?;
        let video = media_command(
            &input,
            "ffmpeg",
            &[
                "-noautorotate",
                "-i",
                "fd:",
                "-map",
                "0:v:0",
                "-vf",
                &filter,
                "-frames:v",
                &frames.to_string(),
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ],
            |stream| read_video(stream, (w, h), (width, height), frames),
        )?;
        r.frames = Some(video);
    }
    if let Some(audio) = probe.streams.iter().find(|s| s.codec_type == "audio") {
        let channels = audio
            .channels
            .filter(|c| matches!(c, 1 | 2))
            .ok_or("reference audio must be mono or stereo")?;
        let rate = audio
            .sample_rate
            .as_deref()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&rate| rate > 0)
            .ok_or("missing reference sample rate")?;
        let samples = frames
            .checked_mul(rate)
            .map(|n| n / 24)
            .filter(|&n| n > 0 && n <= MAX_MEDIA / (4 * channels))
            .ok_or("invalid or oversized native audio buffer")?;
        let filter = format!("atrim=end_sample={samples}");
        let data = media_command(
            &input,
            "ffmpeg",
            &[
                "-i", "fd:", "-map", "0:a:0", "-af", &filter, "-f", "f32le", "pipe:1",
            ],
            |input| bounded(input, samples * channels * 4),
        )?;
        if data.is_empty() || !data.len().is_multiple_of(4 * channels) {
            return Err("invalid reference audio length".into());
        }
        for sample in data.as_chunks::<4>().0 {
            let x = f32::from_le_bytes(*sample);
            if !x.is_finite() {
                return Err("nonfinite reference audio".into());
            }
            r.pcm.push(x);
            if channels == 1 {
                r.pcm.push(x);
            }
        }
        r.pcm = resample_reference(r.pcm, rate);
    } else if kind == Kind::Audio {
        return Err("missing audio stream".into());
    }
    Ok(r)
}

// Reuse the video writer and publish only the final multiplexed file.
pub(super) fn write(output: &Output, path: &Path, overwrite: bool) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir = private_directory(parent)?;
    let silent = dir.0.join("silent.mp4");
    let tmp = dir.0.join("output.mp4");
    let (w, h) = (output.video.width, output.video.height);
    write_frames(&silent, false, w, h, 24, |writer| {
        for rgb in output.video.rgb.chunks_exact(w * h * 3) {
            let frame = image::RgbImage::from_raw(w as u32, h as u32, rgb.to_vec())
                .ok_or("invalid frame")?;
            writer.write_frame(&frame)?;
        }
        Ok(())
    })?;
    let mut ffmpeg = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(silent)
        .args([
            "-f",
            "f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ])
        .arg(&tmp)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let bytes: Vec<_> = output.pcm.iter().flat_map(|v| v.to_le_bytes()).collect();
    let result = ffmpeg.stdin.take().unwrap().write_all(&bytes);
    let status = ffmpeg.wait().map_err(|e| e.to_string())?;
    result.map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!("ffmpeg mux exited with {status}"));
    }
    if overwrite {
        std::fs::rename(&tmp, path)
    } else {
        std::fs::hard_link(&tmp, path)
    }
    .map_err(|e| format!("publish {}: {e}", path.display()))
}

fn request(cli: &CliOptions, variant: Variant) -> Result<Request, String> {
    if let Some(path) = &cli.video_request {
        let data = if path == Path::new("-") {
            bounded(std::io::stdin().lock(), MAX_JSON)?
        } else {
            bounded(File::open(path).map_err(|e| e.to_string())?, MAX_JSON)?
        };
        let req: Request =
            serde_json::from_slice(&data).map_err(|e| format!("invalid --video-request: {e}"))?;
        if req.model.is_some() {
            return Err("use --model to select the CLI checkpoint".into());
        }
        return Ok(req);
    }
    let mut references = Vec::new();
    if let Some(path) = &cli.image {
        let kind = if variant == Variant::Fl2va {
            Kind::First
        } else {
            Kind::Image
        };
        references.push(Input {
            kind,
            path: Some(path.clone()),
            data: None,
        });
    }
    for path in &cli.references {
        let kind = if variant == Variant::Fl2va {
            Kind::Last
        } else {
            Kind::Image
        };
        references.push(Input {
            kind,
            path: Some(path.clone()),
            data: None,
        });
    }
    Ok(Request {
        prompt: cli
            .prompt
            .clone()
            .ok_or("use --prompt or --video-request")?,
        references,
        model: None,
        width: None,
        height: None,
        frames: None,
        allow_short_video: false,
        fps: None,
        steps: None,
        seed: None,
        flow_shift: None,
        audio_flow_shift: None,
        reference_image_short_edge: None,
        canvas_short_edge: None,
    })
}

pub fn run_cli(
    source: Arc<dyn TensorSource>,
    cli: &CliOptions,
    threads: usize,
) -> Result<(), String> {
    let defaults = defaults(cli, false)?;
    let out = cli
        .out
        .as_deref()
        .ok_or("joint video generation requires --out video.mp4")?;
    if out.extension().and_then(|s| s.to_str()) != Some("mp4") {
        return Err("output must end in .mp4".into());
    }
    if out.is_dir()
        || out
            .parent()
            .is_some_and(|p| !p.as_os_str().is_empty() && !p.is_dir())
    {
        return Err(format!("invalid output path: {}", out.display()));
    }
    if !cli.overwrite && out.exists() {
        return Err(format!("output already exists: {}", out.display()));
    }
    require_ffmpeg()?;
    let engine = Engine::load(source, threads)?;
    let req = request(cli, engine.variant())?;
    let options = req.validate(&defaults, engine.variant(), false)?;
    let (prompt, refs) = req.decode(&options)?;
    let output = engine.generate(&prompt, refs, &options, cli.compute_policy())?;
    write(&output, out, cli.overwrite)?;
    println!(
        "{}",
        serde_json::json!({"path":out,"width":output.video.width,"height":output.video.height,"frames":options.aligned_frames(),"fps":24,"sample_rate":32000,"channels":2,"seed":options.seed})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn inline_only_for_http_and_no_ambiguous_media() {
        let request: Request = serde_json::from_value(
            json!({"prompt":"cat","references":[{"kind":"last","path":"/missing.png"}]}),
        )
        .unwrap();
        let opts = Options::default();
        request.validate(&opts, Variant::Fl2va, false).unwrap();
        assert!(request
            .validate(&opts, Variant::Fl2va, true)
            .unwrap_err()
            .contains("local paths"));
        for reference in [
            json!({"kind":"first","data":"aaa","path":"file"}),
            json!({"kind":"first"}),
            json!({"kind":"audio","data":"AA=="}),
        ] {
            let r: Request =
                serde_json::from_value(json!({"prompt":"cat","references":[reference]})).unwrap();
            assert!(r.validate(&opts, Variant::Fl2va, false).is_err());
        }
        assert!(serde_json::from_value::<Request>(json!({"prompt":"cat","stream":true})).is_err());
        let req: Request = serde_json::from_value(
            json!({"prompt":"ok","references":[{"kind":"first","data":"%%%"}]}),
        )
        .unwrap();
        assert!(req.decode(&opts).is_err());
    }

    #[test]
    fn cli_validates_joint_flags_and_rejects_ignored_values() {
        let parse = |extra: &[&str]| {
            let mut args = vec![
                "rust-model-inference".to_string(),
                "--model".into(),
                "file.gguf".into(),
            ];
            args.extend(extra.iter().map(|s| s.to_string()));
            crate::app::parse_cli_options(&args).unwrap()
        };
        assert!(defaults(&parse(&["--video-frames", "22"]), false).is_err());
        assert!(defaults(&parse(&["--serve", "--allow-short-video"]), true).is_err());
        for http in [false, true] {
            let mut body = json!({"prompt":"cat", "frames":22});
            let req: Request = serde_json::from_value(body.clone()).unwrap();
            assert!(req
                .validate(&Options::default(), Variant::Fl2va, http)
                .is_err());
            body["allow_short_video"] = json!(true);
            let req: Request = serde_json::from_value(body).unwrap();
            req.validate(&Options::default(), Variant::Fl2va, http)
                .unwrap();
        }
        let cli = parse(&[
            "--prompt",
            "cat",
            "--image",
            "a.png",
            "--reference",
            "b.png",
            "--out",
            "x.mp4",
            "--allow-short-video",
            "--video-frames",
            "22",
            "--steps",
            "2",
        ]);
        let d = defaults(&cli, false).unwrap();
        assert_eq!((d.steps, d.frames), (2, 22));
        assert!(defaults(&cli, true).is_err());
        let req = request(&cli, Variant::Fl2va).unwrap();
        req.validate(&d, Variant::Fl2va, false).unwrap();
        assert_eq!(req.references[1].kind, Kind::Last);
        for flags in [
            &["--fps", "25"][..],
            &["--seed", "-1"],
            &["--video-request", "x.json", "--prompt", "cat"],
            &["--max-tokens", "5"],
        ] {
            assert!(defaults(&parse(flags), false).is_err());
        }
    }

    #[test]
    fn frame_rate_must_be_a_positive_rational() {
        let stream = |avg: &str, nominal: &str| {
            serde_json::from_value::<Stream>(json!({
                "codec_type": "video",
                "avg_frame_rate": avg,
                "r_frame_rate": nominal,
            }))
            .unwrap()
        };
        assert_eq!(
            stream("30000/1001", "30/1").video_filter().unwrap(),
            "settb=1001/30000,setpts=N,fps=24"
        );
        assert_eq!(
            stream("0/0", "48/1").video_filter().unwrap(),
            "settb=1/48,setpts=N,fps=24"
        );
        for invalid in [
            "0/0",
            "24/0",
            "24/-1",
            "a/b",
            "24/1,extra",
            "999999999999/1",
        ] {
            assert!(stream(invalid, "0/0").video_filter().is_err());
        }
    }

    #[test]
    fn frame_reader_bounds_output_and_rejects_partial_or_short_clips() {
        let pixels = vec![78; 32 * 32 * 3 * 14];
        let out = read_video(&pixels[..], (32, 32), (64, 64), 13).unwrap();
        assert_eq!(out.rgb.len(), 13 * 64 * 64 * 3);
        assert!(out.rgb.iter().all(|v| *v == 78));
        assert!(read_video(&pixels[..pixels.len() - 1], (32, 32), (32, 32), 14).is_err());
        assert!(read_video(&pixels[..12 * 32 * 32 * 3], (32, 32), (32, 32), 14).is_err());
    }

    #[test]
    #[ignore = "requires ffmpeg and H3_FIXTURES from tools.oracle.minimax_h3.media"]
    fn mixed_reference_files_match_processor_inputs() {
        let dir = PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
        let opts = Options {
            frames: 39,
            canvas_short_edge: 32,
            ..Options::default()
        };
        let clip = decode(
            Kind::Video,
            &std::fs::read(dir.join("clip.mkv")).unwrap(),
            &opts,
        )
        .unwrap();
        let frames = clip.frames.unwrap();
        assert_eq!(
            (frames.width, frames.height, frames.rgb.len()),
            (64, 32, 25 * 32 * 64 * 3)
        );
        assert!(frames
            .rgb
            .iter()
            .copied()
            .eq((0..25 * 32 * 64 * 3).map(|i| (i % 251) as u8)));
        assert_eq!(clip.pcm.len(), 1601 * 2);
        let audio = decode(
            Kind::Audio,
            &std::fs::read(dir.join("audio.wav")).unwrap(),
            &opts,
        )
        .unwrap();
        assert_eq!(audio.pcm.len(), 2401 * 2);
        for (i, row) in audio.pcm.as_chunks::<2>().0.iter().enumerate() {
            assert!((row[0] * 32768. - ((i * 521 % 12000) as f32 - 6000.)).abs() < 0.001);
            assert!((row[1] * 32768. - ((i * 997 % 7200) as f32 - 3600.)).abs() < 0.001);
        }
    }

    #[test]
    #[ignore = "requires ffmpeg and H3_FIXTURES from tools.oracle.minimax_h3.media --resampling"]
    fn native_rate_audio_matches_diffusers() {
        let dir = PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
        let opts = Options {
            frames: 22,
            ..Options::default()
        };
        for rate in [16000, 22050, 44100, 48000] {
            let raw = std::fs::read(dir.join(format!("ref-{rate}.wav"))).unwrap();
            let audio = decode(Kind::Audio, &raw, &opts).unwrap();
            let reference = std::fs::read(dir.join(format!("ref-{rate}.f32"))).unwrap();
            assert_eq!(audio.pcm.len() * 4, reference.len());
            let (mut error, mut power) = (0., 0.);
            for (&x, &bytes) in audio.pcm.iter().zip(reference.as_chunks::<4>().0) {
                let y = f32::from_le_bytes(bytes) as f64;
                error += (x as f64 - y).powi(2);
                power += y * y;
            }
            let rel = (error / power).sqrt();
            eprintln!("reference audio {rate} Hz: rel_rmse={rel}");
            assert!(rel < 0.0002);
        }
    }

    #[test]
    #[ignore = "requires ffmpeg and H3_FIXTURES generated by media --resampling"]
    fn native_frame_rates_match_diffusers() {
        let dir = PathBuf::from(std::env::var("H3_FIXTURES").unwrap());
        let opts = Options {
            frames: 39,
            canvas_short_edge: 32,
            ..Options::default()
        };
        for rate in ["48", "ntsc", "12"] {
            let bytes = std::fs::read(dir.join(format!("rate-{rate}.mkv"))).unwrap();
            let expected = std::fs::read(dir.join(format!("rate-{rate}.indices"))).unwrap();
            let clip = decode(Kind::Video, &bytes, &opts).unwrap();
            let frames = clip.frames.unwrap();
            assert_eq!((frames.width, frames.height), (32, 32));
            let indices = frames
                .rgb
                .iter()
                .step_by(32 * 32 * 3)
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(indices, expected, "source frame indices at {rate}");
        }
    }

    #[test]
    #[ignore = "requires ffmpeg and ffprobe with fd input"]
    fn joint_video_mux_round_trips_stereo_and_rgb() {
        let d = private_directory(&std::env::temp_dir()).unwrap();
        let path = d.0.join("roundtrip.mp4");
        let video = Frames {
            width: 32,
            height: 32,
            rgb: vec![128; 22 * 32 * 32 * 3],
        };
        let pcm = (0..29600)
            .flat_map(|i| [(i as f32 * 0.1).sin() * 0.2, 0.])
            .collect();
        let output = Output { video, pcm };
        write(&output, &path, false).unwrap();
        assert!(write(&output, &path, false).is_err());
        let bytes = std::fs::read(path).unwrap();
        let opts = Options {
            frames: 22,
            canvas_short_edge: 32,
            ..Options::default()
        };
        let decoded = decode(Kind::Video, &bytes, &opts).unwrap();
        assert_eq!(decoded.frames.unwrap().rgb.len(), 22 * 32 * 32 * 3);
        assert_eq!(decoded.pcm.len(), (22 * 32000 / 24) * 2);
        assert!(decoded.pcm.iter().step_by(2).any(|x| x.abs() > 0.1));
        assert!(decoded
            .pcm
            .iter()
            .skip(1)
            .step_by(2)
            .all(|x| x.abs() < 0.01));
        assert!(decode(Kind::Video, b"bad input", &opts).is_err());
    }
}
