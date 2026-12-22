//! Integration test for the request body ceiling.
//!
//! The ceiling is a **memory guard**, not a policy limit: the policy limit is
//! the model's context, and the server checks that in tokens ("Prompt (N
//! tokens) plus output budget (M) exceeds model context (C)" -> 400). A body
//! the token check rejects must come back as the model's own 400, not as
//! Axum's 413, and the ceiling has to grow with the context instead of being
//! a fixed constant that would silently become a policy limit of its own.
//!
//! The cheap test sends a prompt of a few MiB: it pins that the request
//! reaches the handler at all (Axum's 2 MiB default would answer 413 before
//! the model saw it). The heavy test uploads more than the old fixed 32 MiB
//! constant and pins that the ceiling now scales with the context.

use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The text GGUF the server runs on.
///
/// `RMI_BODY_LIMIT_MODEL` wins; otherwise the checkout's own Qwen3-0.6B is
/// used when it is there. `None` means the test skips: a checkout without
/// the checkpoint has a green suite, not a red one.
fn model_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("RMI_BODY_LIMIT_MODEL") {
        return Some(PathBuf::from(path));
    }
    let default = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf");
    default.is_file().then_some(default)
}

/// The default model only: the heavy test's body size is derived from the
/// ceiling that model's context buys.
fn default_model_path() -> Option<PathBuf> {
    let default = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf");
    default.is_file().then_some(default)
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
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--threads")
        .arg("4")
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd.spawn().expect("spawn rust-model-server");
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(200)).is_ok() {
            std::thread::sleep(Duration::from_millis(500));
            if std::process::Command::new("curl")
                .args(["-s", "-m", "2", &format!("http://{addr}/v1/models")])
                .output()
                .map(|o| !o.stdout.is_empty())
                .unwrap_or(false)
            {
                return ServerGuard { child, addr };
            }
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    panic!("rust-model-server never became reachable on {addr}");
}

/// Write a request body whose payload field carries at least `prompt_bytes`
/// of ASCII characters, and return its path.
///
/// The five endpoints the ceiling has to cover take different envelopes, so
/// the field the big text goes into is a parameter.
fn write_body(dir: &Path, prompt_bytes: usize, envelope: Body) -> PathBuf {
    let path = dir.join("body.json");
    let mut file = std::fs::File::create(&path).expect("create body");
    let text = "a ".repeat(64 * 1024);
    let mut written = 0;
    let mut write_prompt = |file: &mut std::fs::File| {
        while written < prompt_bytes {
            let take = text.len().min(prompt_bytes - written);
            file.write_all(&text.as_bytes()[..take])
                .expect("write body");
            written += take;
        }
    };
    match envelope {
        Body::Chat => {
            file.write_all(br#"{"messages":[{"role":"user","content":""#)
                .expect("write body");
            write_prompt(&mut file);
            file.write_all(br#""}]}"#).expect("write body");
        }
        Body::Messages => {
            file.write_all(br#"{"max_tokens":8,"messages":[{"role":"user","content":""#)
                .expect("write body");
            write_prompt(&mut file);
            file.write_all(br#""}]}"#).expect("write body");
        }
        Body::Responses => {
            file.write_all(br#"{"input":""#).expect("write body");
            write_prompt(&mut file);
            file.write_all(br#""}"#).expect("write body");
        }
        Body::JevScore => {
            file.write_all(br#"{"context":""#).expect("write body");
            write_prompt(&mut file);
            file.write_all(br#"","questions":[{"text":"q","options":["a","b"]}]}"#)
                .expect("write body");
        }
        Body::JevGrouped => {
            file.write_all(br#"{"context":""#).expect("write body");
            write_prompt(&mut file);
            file.write_all(
                br#"","questions":[{"text":"q","groups":[{"label":"g","options":["a","b"]}]}]}"#,
            )
            .expect("write body");
        }
    }
    file.flush().expect("flush body");
    path
}

/// The request envelopes the ceiling has to cover.
#[derive(Clone, Copy)]
enum Body {
    Chat,
    Messages,
    Responses,
    JevScore,
    JevGrouped,
}

impl Body {
    fn path(self) -> &'static str {
        match self {
            Body::Chat => "/v1/chat/completions",
            Body::Messages => "/v1/messages",
            Body::Responses => "/v1/responses",
            Body::JevScore => "/v1/jev/score",
            Body::JevGrouped => "/v1/jev/grouped",
        }
    }
}

/// POST the body file and return the status code and the response text.
fn post_body(addr: SocketAddr, path: &str, body: &Path) -> (u16, String) {
    let out = Command::new("curl")
        .arg("-s")
        .arg("-m")
        .arg("600")
        .arg("-X")
        .arg("POST")
        .arg(format!("http://{addr}{path}"))
        .arg("-H")
        .arg("Content-Type: application/json")
        .arg("--data-binary")
        .arg(format!("@{}", body.display()))
        .arg("-w")
        .arg("\n%{http_code}")
        .output()
        .expect("curl POST body");
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let (body, code) = text.rsplit_once('\n').expect("status line");
    (code.trim().parse().expect("status code"), body.to_string())
}

#[test]
fn body_over_two_mib_reaches_the_model_side_check() {
    let Some(path) = model_path() else {
        eprintln!("skipping: set RMI_BODY_LIMIT_MODEL to enable this test");
        return;
    };
    let server = spawn_server(&path);
    let dir = std::env::temp_dir().join(format!("rmi-body-limit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    for envelope in [
        Body::Chat,
        Body::Messages,
        Body::Responses,
        Body::JevScore,
        Body::JevGrouped,
    ] {
        let body = write_body(&dir, 3 * 1024 * 1024, envelope);
        let (code, text) = post_body(server.addr, envelope.path(), &body);
        // 413 would mean a byte ceiling rejected the body before the model
        // saw it; the policy limit is the context, and it answers 400.
        assert_eq!(
            code,
            400,
            "{}: expected the model's own 400, not a body-limit rejection: {text}",
            envelope.path()
        );
        assert!(
            text.contains("exceeds model context"),
            "{}: expected the context check to name the context: {text}",
            envelope.path()
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The old fixed ceiling was 32 MiB. A body past it has to reach the model
/// as well, because the ceiling now scales with the model's context.
///
/// Heavy: the upload is 33 MiB, so the test is opt-in.
#[test]
#[ignore = "uploads 33 MiB; run it explicitly"]
fn body_past_the_old_fixed_ceiling_reaches_the_model_side_check() {
    let Some(path) = default_model_path() else {
        eprintln!("skipping: no local Qwen3-0.6B checkpoint");
        return;
    };
    let server = spawn_server(&path);
    let dir = std::env::temp_dir().join(format!("rmi-body-limit-big-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // 33 MiB: over the old fixed 32 MiB ceiling, under the ceiling the
    // model's context buys (32 MiB floor + 64 bytes per context token).
    let body = write_body(&dir, 33 * 1024 * 1024, Body::Chat);
    let (code, text) = post_body(server.addr, Body::Chat.path(), &body);
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(
        code, 400,
        "expected the model's own 400, not a body-limit rejection: {text}"
    );
    assert!(
        text.contains("exceeds model context"),
        "expected the context check to name the context: {text}"
    );
}
