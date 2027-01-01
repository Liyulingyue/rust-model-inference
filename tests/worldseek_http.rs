//! HTTP coverage for WorldSeek-Embedding-Mini's `/v1/embeddings`.
//!
//! The llama.cpp server accepts the OpenAI content-list form
//! (`input: [{"content": [{"type":"image_url", ...}, ...]}]`) as well as a
//! plain string / array of strings. These tests pin the rust server doing
//! the same: a content-list item with an image is folded into the server's
//! media path (text stays as the prompt, base64 payload decoded from the
//! data URL), and video/audio content blocks are refused (the model has no
//! audio tower).
//!
//! Run with:
//!   RMI_WORLDSEEK=/path/to/WorldSeek-Embedding-Mini-mixed34.gguf \
//!   RMI_WORLDSEEK_MMPROJ=/path/to/mmproj-WorldSeek-Embedding-Mini-mixed34.gguf \
//!   cargo test --profile release-fast --test worldseek_http

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn text_model() -> Option<PathBuf> {
    let path = std::env::var_os("RMI_WORLDSEEK")?;
    Some(PathBuf::from(path))
}

fn mmproj() -> Option<PathBuf> {
    let path = std::env::var_os("RMI_WORLDSEEK_MMPROJ")?;
    Some(PathBuf::from(path))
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

fn spawn_server(gguf: &Path, mmproj: &Path) -> ServerGuard {
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/release-fast/rust-model-server");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let child = Command::new(&bin)
        .arg("--model")
        .arg(gguf)
        .arg("--mmproj")
        .arg(mmproj)
        .arg("--embedding")
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--threads")
        .arg("4")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn rust-model-server");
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

fn post(addr: SocketAddr, body: &str) -> (u16, serde_json::Value) {
    let out = Command::new("curl")
        .arg("-s")
        .arg("-m")
        .arg("600")
        .arg("-w")
        .arg("\n%{http_code}")
        .arg("-X")
        .arg("POST")
        .arg(format!("http://{addr}/v1/embeddings"))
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
        serde_json::from_str(payload).unwrap_or_else(|_| serde_json::Value::Null),
    )
}

fn base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn png_bytes() -> Vec<u8> {
    let mut image = image::RgbImage::new(48, 48);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        *pixel = image::Rgb([(x * 5) as u8, (y * 5) as u8, ((x + y) * 3) as u8]);
    }
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .expect("encode the PNG");
    bytes.into_inner()
}

#[test]
fn content_list_image_url_is_folded_into_the_media_path() {
    let (Some(gguf), Some(mmproj)) = (text_model(), mmproj()) else {
        eprintln!("RMI_WORLDSEEK/RMI_WORLDSEEK_MMPROJ unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf, &mmproj);
    let png = base64(&png_bytes());
    let body = format!(
        r#"{{"input":[{{"content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{png}"}}}}]}}],"encoding_format":"float"}}"#
    );
    let (code, payload) = post(server.addr, &body);
    assert_eq!(code, 200, "image content-list failed: {payload}");
    let embedding = payload["data"][0]["embedding"]
        .as_array()
        .expect("the response carries an embedding array");
    assert_eq!(embedding.len(), 768);
    let norm = embedding
        .iter()
        .map(|v| v.as_f64().unwrap() * v.as_f64().unwrap())
        .sum::<f64>()
        .sqrt();
    assert!(
        (norm - 1.0).abs() < 1e-5,
        "the WorldSeek media embedding is L2-normalized (norm={norm})"
    );
}

#[test]
fn content_list_mixed_text_and_image_makes_one_prompt() {
    let (Some(gguf), Some(mmproj)) = (text_model(), mmproj()) else {
        eprintln!("RMI_WORLDSEEK/RMI_WORLDSEEK_MMPROJ unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf, &mmproj);
    let png = base64(&png_bytes());
    let body = format!(
        r#"{{"input":[{{"content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{png}"}}}},{{"type":"text","text":"a photo of a cat"}}]}}],"encoding_format":"float"}}"#
    );
    let (code, payload) = post(server.addr, &body);
    assert_eq!(code, 200, "image+text content-list failed: {payload}");
    let embedding = payload["data"][0]["embedding"]
        .as_array()
        .expect("the response carries an embedding array");
    assert_eq!(embedding.len(), 768);
}

#[test]
fn worldseek_video_and_audio_are_refused() {
    let (Some(gguf), Some(mmproj)) = (text_model(), mmproj()) else {
        eprintln!("RMI_WORLDSEEK/RMI_WORLDSEEK_MMPROJ unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf, &mmproj);
    for block in [
        r#"{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAA"}}"#,
        r#"{"type":"input_audio","input_audio":{"data":"c2FtcGxl","format":"wav"}}"#,
    ] {
        let body = format!(r#"{{"input":[{{"content":[{block}]}}]}}"#);
        let (code, payload) = post(server.addr, &body);
        assert_eq!(code, 400, "video/audio should be refused: {payload}");
        let error = payload["error"].as_str().unwrap_or_default();
        assert!(
            error.contains("accepts an image") && !error.contains("WorldSeek"),
            "the server should report a generic capability error: {payload}"
        );
    }
}

#[test]
fn content_list_string_inputs_stay_text() {
    let (Some(gguf), Some(mmproj)) = (text_model(), mmproj()) else {
        eprintln!("RMI_WORLDSEEK/RMI_WORLDSEEK_MMPROJ unset; skipping the HTTP check");
        return;
    };
    let server = spawn_server(&gguf, &mmproj);
    let (code, payload) = post(
        server.addr,
        r#"{"input":["a photo of a cat","the quick brown fox"],"encoding_format":"float"}"#,
    );
    assert_eq!(code, 200, "text array failed: {payload}");
    assert_eq!(payload["data"].as_array().map(|v| v.len()), Some(2));
}
