//! HTTP coverage for the EmbeddingGemma-2 embedding endpoint.
//!
//! The CLI could embed a text, an image and an audio clip out of the single
//! GGUF, but the server refused every media request with "Multimodal
//! embedding requires --mmproj on server startup" -- EmbeddingGemma-2 keeps
//! its text, vision and audio towers in one file, so it needs no projector.
//! These tests pin the server's media path against the CLI's, and the
//! refusal that is left (video, which the model does not implement).
//!
//! Run with:
//!   RMI_EMBEDDINGGEMMA_2=/path/to/embeddinggemma-2-F16.gguf \
//!   cargo test --profile release-fast --test embeddinggemma_2_http
//!
//! The server binary has to be built first:
//!   cargo build --profile release-fast --bin rust-model-server

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The checkpoint the server loads.
fn model() -> Option<PathBuf> {
    let path = std::env::var_os("RMI_EMBEDDINGGEMMA_2")?;
    Some(PathBuf::from(path))
}

fn pick_free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    port
}

struct ServerGuard {
    child: Child,
    addr: SocketAddr,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn spawn_server(gguf: &Path) -> ServerGuard {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/release-fast/rust-model-server");
    let port = pick_free_port();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let mut cmd = Command::new(&bin);
    cmd.arg("--model")
        .arg(gguf)
        .arg("--embedding")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--threads")
        .arg("4")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd.spawn().expect("spawn rust-model-server");
    let guard = ServerGuard { child, addr };
    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        if std::net::TcpStream::connect_timeout(&guard.addr, Duration::from_millis(200)).is_ok() {
            std::thread::sleep(Duration::from_millis(500));
            if Command::new("curl")
                .args(["-s", "-m", "2", &format!("http://{}/v1/models", guard.addr)])
                .output()
                .map(|out| !out.stdout.is_empty())
                .unwrap_or(false)
            {
                return guard;
            }
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    panic!("the server did not come up on {addr}");
}

fn post(addr: SocketAddr, path: &str, body: &str) -> (u16, serde_json::Value) {
    let out = Command::new("curl")
        .arg("-s")
        .arg("-m")
        .arg("600")
        .arg("-w")
        .arg("\n%{http_code}")
        .arg("-X")
        .arg("POST")
        .arg(format!("http://{addr}{path}"))
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("-d")
        .arg(body)
        .output()
        .expect("curl POST");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let (payload, code) = text.rsplit_once('\n').expect("curl wrote a status line");
    (
        code.trim().parse().expect("status code"),
        serde_json::from_str(payload).unwrap_or_else(|error| panic!("parse {payload}: {error}")),
    )
}

fn embedding_of(payload: &serde_json::Value) -> Vec<f32> {
    payload["data"][0]["embedding"]
        .as_array()
        .expect("the response carries an embedding array")
        .iter()
        .map(|value| value.as_f64().expect("a numeric embedding value") as f32)
        .collect()
}

fn relative_l2(actual: &[f32], expected: &[f32]) -> f64 {
    let difference: f64 = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| f64::from(*a - *b) * f64::from(*a - *b))
        .sum();
    let norm: f64 = expected.iter().map(|b| f64::from(*b) * f64::from(*b)).sum();
    (difference / norm).sqrt()
}

/// A small deterministic PNG, so the media request does not depend on a file
/// in the repository.
fn png_bytes() -> Vec<u8> {
    let mut image = image::RgbImage::new(64, 64);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        *pixel = image::Rgb([(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8]);
    }
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("encode the PNG");
    bytes.into_inner()
}

fn base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The CLI's embedding of the same image, for the agreement check.
fn cli_image_embedding(gguf: &Path, png: &[u8]) -> Vec<f32> {
    let bin =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("target/release-fast/rust-model-inference");
    let path = std::env::temp_dir().join(format!(
        "rmi-eg2-http-{}.png",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&path, png).expect("write the PNG");
    let out = Command::new(&bin)
        .arg("--model")
        .arg(gguf)
        .arg("--embedding")
        .arg("--image")
        .arg(&path)
        .arg("--embedding-output")
        .arg("raw")
        .arg("--threads")
        .arg("4")
        .output()
        .expect("run the CLI");
    let _ = std::fs::remove_file(&path);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let line = text
        .lines()
        .find(|line| line.starts_with("embedding_raw:"))
        .expect("the CLI printed the embedding");
    line.trim_start_matches("embedding_raw:")
        .split_whitespace()
        .map(|value| value.parse::<f32>().expect("a numeric embedding value"))
        .collect()
}

/// The CLI's embedding of the same text, for the agreement check.
fn cli_text_embedding(gguf: &Path, prompt: &str) -> Vec<f32> {
    let bin =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("target/release-fast/rust-model-inference");
    let out = Command::new(&bin)
        .arg("--model")
        .arg(gguf)
        .arg("--embedding")
        .arg("--prompt")
        .arg(prompt)
        .arg("--embedding-output")
        .arg("raw")
        .arg("--threads")
        .arg("4")
        .output()
        .expect("run the CLI");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let line = text
        .lines()
        .find(|line| line.starts_with("embedding_raw:"))
        .expect("the CLI printed the embedding");
    line.trim_start_matches("embedding_raw:")
        .split_whitespace()
        .map(|value| value.parse::<f32>().expect("a numeric embedding value"))
        .collect()
}

#[test]
fn the_text_endpoint_answers_with_768_dimensions() {
    let Some(gguf) = model() else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf);
    let (code, payload) = post(
        server.addr,
        "/v1/embeddings",
        r#"{"input":"a photo of a cat"}"#,
    );
    assert_eq!(code, 200, "the text request failed: {payload}");
    let embedding = embedding_of(&payload);
    assert_eq!(embedding.len(), 768);

    let expected = cli_text_embedding(&gguf, "a photo of a cat");
    assert_eq!(expected.len(), 768);
    let delta = relative_l2(&embedding, &expected);
    assert!(
        delta < 1e-5,
        "the server and the CLI disagree: relative L2 {delta:.3e}"
    );
}

#[test]
fn the_image_endpoint_agrees_with_the_cli() {
    let Some(gguf) = model() else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the HTTP check");
        return;
    };
    let png = png_bytes();
    let server = spawn_server(&gguf);
    let (code, payload) = post(
        server.addr,
        "/v1/embeddings",
        &format!(r#"{{"image":"{}"}}"#, base64(&png)),
    );
    assert_eq!(code, 200, "the image request failed: {payload}");
    let embedding = embedding_of(&payload);
    assert_eq!(embedding.len(), 768);

    let expected = cli_image_embedding(&gguf, &png);
    assert_eq!(expected.len(), 768);
    let delta = relative_l2(&embedding, &expected);
    assert!(
        delta < 1e-5,
        "the server and the CLI disagree: relative L2 {delta:.3e}"
    );
}

#[test]
fn the_video_endpoint_is_refused_with_the_models_own_message() {
    let Some(gguf) = model() else {
        eprintln!("RMI_EMBEDDINGGEMMA_2 is unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf);
    let (code, payload) = post(server.addr, "/v1/embeddings", r#"{"video":"AAAA"}"#);
    assert_eq!(code, 400);
    assert!(
        payload["error"]
            .as_str()
            .unwrap_or_default()
            .contains("video embedding is not implemented"),
        "unexpected error: {payload}"
    );
}
