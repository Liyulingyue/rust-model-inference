use crate::models::sophon_realtime::video::{
    patch_timestamps, resize, resized_dimensions, sample_frames,
};
use crate::ops::generation_runtime::VideoInput;
use image::RgbImage;
use serde_json::Value;
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{ChildStdout, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

pub(crate) const MAX_PACKET_BYTES: usize = 32_000_000;
const MAX_FRAME_PIXELS: u64 = 8_294_400;
const DECODE_TIMEOUT: Duration = Duration::from_secs(120);
static NEXT_UPLOAD: AtomicU64 = AtomicU64::new(0);

struct Upload(PathBuf);

impl Drop for Upload {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    EdgeInstant,
    WallBrain,
    MiniCpmO,
    MuseGlimmer,
    Sophon,
}

impl Profile {
    pub(crate) fn for_model(source: &dyn crate::core::tensor::TensorSource, arch: &str) -> Self {
        match arch {
            crate::models::edgeinstant::ARCH => Self::EdgeInstant,
            "qwen35" => Self::WallBrain,
            _ if crate::models::minicpmo::matches(source) => Self::MiniCpmO,
            crate::models::muse_glimmer::ARCH => Self::MuseGlimmer,
            _ => Self::Sophon,
        }
    }
}

pub(crate) fn decode_upload(bytes: &[u8], profile: Profile) -> Result<VideoInput, String> {
    if bytes.is_empty() || bytes.len() > MAX_PACKET_BYTES {
        return Err("video upload must contain 1 to 32,000,000 bytes".into());
    }
    let path = std::env::temp_dir().join(format!(
        "rmi-video-{}-{}",
        std::process::id(),
        NEXT_UPLOAD.fetch_add(1, Ordering::Relaxed),
    ));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&path)
        .map_err(|e| format!("create video upload: {e}"))?;
    let upload = Upload(path);
    file.write_all(bytes)
        .map_err(|e| format!("write video upload: {e}"))?;
    drop(file);
    decode(&upload.0, profile)
}

fn input(program: &str) -> Command {
    let mut command = Command::new(program);
    command.args([
        "-v",
        "error",
        "-threads",
        "1",
        "-max_pixels",
        &MAX_FRAME_PIXELS.to_string(),
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,matroska,webm,avi",
    ]);
    command
}

fn read_process<T: Send>(
    mut command: Command,
    read: impl FnOnce(ChildStdout) -> Result<T, String> + Send,
) -> Result<T, String> {
    let program = command.get_program().to_string_lossy().into_owned();
    let mut child = command
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("video decoding needs {program} on PATH: {e}"))?;
    let pipe = child.stdout.take().expect("piped stdout");
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| read(pipe));
        let deadline = Instant::now() + DECODE_TIMEOUT;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(status),
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Ok(None) => break Err(format!("{program} exceeded the video decode deadline")),
                Err(e) => break Err(format!("wait for {program}: {e}")),
            }
        };
        if status.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        if !status?.success() {
            return Err(format!("{program} could not decode the requested video"));
        }
        reader
            .join()
            .map_err(|_| format!("{program} video reader failed"))?
    })
}

pub(crate) fn decode(path: &Path, profile: Profile) -> Result<VideoInput, String> {
    if !path.is_file() {
        return Err("video input must be a local file".into());
    }
    let edgeinstant = profile == Profile::EdgeInstant;
    let muse = profile == Profile::MuseGlimmer;
    let mut probe = input("ffprobe");
    let fields = if edgeinstant {
        probe.arg("-show_frames");
        "stream=width,height,avg_frame_rate,start_time:frame=best_effort_timestamp_time:format=start_time,duration"
    } else {
        "stream=width,height,avg_frame_rate,nb_frames,nb_read_frames"
    };
    probe
        .args([
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            fields,
            "-of",
            "json",
            "-i",
        ])
        .arg(path);
    let meta = read_process(probe, |pipe| {
        let mut bytes = Vec::new();
        let limit = if edgeinstant { 4 << 20 } else { 4096 };
        pipe.take(limit + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| e.to_string())?;
        if bytes.len() > limit as usize {
            return Err("video metadata exceeds the probe budget".into());
        }
        serde_json::from_slice::<Value>(&bytes).map_err(|e| format!("invalid video metadata: {e}"))
    })?;
    let stream = &meta["streams"][0];
    let dimension = |key: &str| {
        stream[key]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0)
    };
    let (width, height) = (dimension("width"), dimension("height"));
    let pixels = u64::from(width) * u64::from(height);
    if pixels == 0 || pixels > MAX_FRAME_PIXELS {
        return Err(format!(
            "video frame size must be positive and at most {MAX_FRAME_PIXELS} pixels"
        ));
    }
    let fps = stream["avg_frame_rate"]
        .as_str()
        .and_then(|s| s.split_once('/'))
        .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?))
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .unwrap_or(24.0);
    let (indices, timestamps, target_w, target_h) = if edgeinstant {
        let (indices, timestamps) = crate::models::edgeinstant::video_samples(&meta)?;
        let scale = (65536. / pixels as f64).sqrt().min(1.);
        let w = ((width as f64 * scale) as usize).max(32);
        let h = ((height as f64 * scale) as usize).max(32);
        if w * h * indices.len() > 50_331_648 {
            return Err("EdgeInstant video exceeds decoded pixel budget".into());
        }
        (indices, timestamps, w, h)
    } else {
        let total = ["nb_read_frames", "nb_frames"]
            .iter()
            .find_map(|key| {
                stream[*key]
                    .as_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
            })
            .ok_or("video metadata does not contain a frame count")?;
        if muse {
            let (indices, timestamps) =
                crate::models::muse_glimmer::video::sample_frames(total, fps);
            let (target_w, target_h) =
                crate::models::muse_glimmer::vision::target_dimensions(width, height, true)?;
            if u64::from(target_w) * u64::from(target_h) * indices.len() as u64 > 256_000_000 {
                return Err("Muse Glimmer video exceeds decoded pixel budget".into());
            }
            (indices, timestamps, target_w as usize, target_h as usize)
        } else if profile == Profile::MiniCpmO {
            let (indices, timestamps) = crate::models::minicpmo::video::sample(total, fps)?;
            let scale = (448.0 / (width.max(height) as f64)).min(1.);
            (
                indices,
                timestamps,
                ((width as f64 * scale) as usize).max(1),
                ((height as f64 * scale) as usize).max(1),
            )
        } else {
            let indices = if profile == Profile::WallBrain && total == 1 {
                vec![0]
            } else {
                sample_frames(total, fps)?
            };
            let timestamps = patch_timestamps(&indices, fps);
            let count = indices.len();
            let (target_w, target_h) = if profile == Profile::WallBrain {
                crate::models::wall_brain::resized_dimensions(
                    width as usize,
                    height as usize,
                    Some(count),
                )?
            } else {
                resized_dimensions(width as usize, height as usize, count)?
            };
            (indices, timestamps, target_w, target_h)
        }
    };
    let count = indices.len();
    let scale_with_ffmpeg = edgeinstant || profile == Profile::MiniCpmO;
    let (width, height) = if scale_with_ffmpeg {
        (target_w as u32, target_h as u32)
    } else {
        (width, height)
    };
    let pixels = u64::from(width) * u64::from(height);
    let scale = if scale_with_ffmpeg {
        format!(",scale={width}:{height}")
    } else {
        String::new()
    };
    let select = indices
        .iter()
        .map(|i| format!("eq(n\\,{i})"))
        .collect::<Vec<_>>()
        .join("+");
    let mut decoder = input("ffmpeg");
    decoder.args(["-noautorotate", "-i"]).arg(path).args([
        "-map",
        "0:v:0",
        "-vf",
        // A synthetic CFR timeline prevents FFmpeg from duplicating sampled frames.
        &format!("select={select}{scale},settb=1/1,setpts=N"),
        "-r",
        "1",
        "-frames:v",
        &count.to_string(),
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    let frames = read_process(decoder, move |mut pipe| {
        let stride = pixels as usize * 3;
        let mut frames = Vec::with_capacity(count);
        for _ in 0..count {
            let mut bytes = vec![0; stride];
            pipe.read_exact(&mut bytes)
                .map_err(|e| format!("incomplete video frame selection: {e}"))?;
            let frame =
                RgbImage::from_raw(width, height, bytes).ok_or("invalid decoded video frame")?;
            frames.push(
                if (width as usize, height as usize) == (target_w, target_h) {
                    frame
                } else if muse {
                    image::imageops::resize(
                        &frame,
                        target_w as u32,
                        target_h as u32,
                        image::imageops::FilterType::Lanczos3,
                    )
                } else {
                    resize(&frame, target_w, target_h)?
                },
            );
        }
        if pipe.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
            return Err("video decoder returned extra frames".into());
        }
        Ok(frames)
    })?;
    #[cfg(feature = "parity-trace")]
    crate::parity_trace::report(crate::parity_trace::token_ids(
        if edgeinstant {
            "edgeinstant.video.frame_indices"
        } else if muse {
            "muse-glimmer.video.frame_indices"
        } else if profile == Profile::WallBrain {
            "wall_brain.video.frame_indices"
        } else if profile == Profile::MiniCpmO {
            "minicpmo.video.frame_indices"
        } else {
            "sophon.video.frame_indices"
        },
        &indices.into_iter().map(|i| i as u32).collect::<Vec<_>>(),
    ));
    Ok(VideoInput { frames, timestamps })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires ffmpeg, ffprobe and RMI_SOPHON_VIDEO_FIXTURE on the model host"]
    fn decodes_sampled_frames_with_current_ffmpeg() {
        let path = std::env::var_os("RMI_SOPHON_VIDEO_FIXTURE").unwrap();
        let video = decode(Path::new(&path), Profile::Sophon).unwrap();
        assert_eq!(video.frames.len(), 5);
        assert!(video
            .frames
            .iter()
            .all(|frame| frame.dimensions() == (64, 32)));
        assert_ne!(video.frames[0], video.frames[4]);
        let times: Vec<_> = video.timestamps.iter().map(|t| format!("{t:.3}")).collect();
        assert_eq!(times, ["0.286", "1.429", "2.286"]);
    }
}
