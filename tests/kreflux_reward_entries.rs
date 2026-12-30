//! Real CLI and HTTP entry checks for Kreflux-Reward-9B.
//!
//! Enable with `RMI_KREFLUX_REWARD_GGUF=/path/to/Kreflux-Reward-9B-*.gguf`.
//! Set `RMI_KREFLUX_REWARD_COMPUTE=cpu|auto|vulkan` to choose the compute
//! policy used by both entry points.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

fn model_path() -> Option<PathBuf> {
    std::env::var_os("RMI_KREFLUX_REWARD_GGUF").map(PathBuf::from)
}

fn compute_mode() -> String {
    std::env::var("RMI_KREFLUX_REWARD_COMPUTE").unwrap_or_else(|_| "cpu".into())
}

fn parse_cli_scores(output: &Output) -> Vec<(usize, f32)> {
    assert!(
        output.status.success(),
        "CLI failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.starts_with("rank\t") && !line.is_empty())
        .take_while(|line| !line.starts_with("---"))
        .map(|line| {
            let parts: Vec<_> = line.split('\t').collect();
            assert_eq!(parts.len(), 3, "unexpected CLI line: {line:?}");
            (parts[1].parse().unwrap(), parts[2].parse().unwrap())
        })
        .collect()
}

fn run_cli(gguf: &Path) -> Vec<(usize, f32)> {
    let output = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args([
            "--model",
            gguf.to_str().unwrap(),
            "--rerank",
            "--rerank-query",
            "How can I return a sorted copy of a Python list called values without changing the original?",
            "--rerank-doc",
            "Call sorted(values). It returns a new list and leaves values unchanged.",
            "--rerank-doc",
            "Call values.sort(). It sorts the original list in place.",
            "--threads",
            "4",
            "--compute",
            &compute_mode(),
        ])
        .output()
        .expect("run rust-model-inference");
    parse_cli_scores(&output)
}

fn run_cli_raw(gguf: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args([
            "--model",
            gguf.to_str().unwrap(),
            "--rerank",
            "--rerank-query",
            "prompt",
            "--rerank-doc",
            "response",
            "--threads",
            "4",
        ])
        .args(extra)
        .output()
        .expect("run rust-model-inference")
}

fn run_cli_generic(gguf: &Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args(["--model", gguf.to_str().unwrap(), "--threads", "4"])
        .args(extra)
        .output()
        .expect("run rust-model-inference")
}

fn pick_free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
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
    let port = pick_free_port();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_rust-model-server"))
        .args([
            "--model",
            gguf.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--threads",
            "4",
            "--compute",
            &compute_mode(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn rust-model-server");
    let deadline = Instant::now() + Duration::from_secs(240);
    while Instant::now() < deadline {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok() {
            let output = Command::new("curl")
                .args(["-s", "-m", "3", &format!("http://{addr}/v1/models")])
                .output()
                .ok();
            if output.is_some_and(|out| !out.stdout.is_empty()) {
                return ServerGuard { child, addr };
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    panic!("rust-model-server did not become ready at {addr}");
}

fn post_rerank_body(addr: SocketAddr, body: &str) -> (u16, serde_json::Value) {
    let output = Command::new("curl")
        .args([
            "-sS",
            "-m",
            "240",
            "-w",
            "\n%{http_code}",
            "-X",
            "POST",
            &format!("http://{addr}/v1/rerank"),
            "-H",
            "Content-Type: application/json",
            "-d",
            body,
        ])
        .output()
        .expect("curl /v1/rerank");
    assert!(
        output.status.success(),
        "curl failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("curl output UTF-8");
    let (payload, status) = text.rsplit_once('\n').expect("curl status line");
    let status = status.parse().expect("HTTP status");
    let value = serde_json::from_str(payload)
        .unwrap_or_else(|error| panic!("invalid JSON ({error}): {payload}"));
    (status, value)
}

fn post_rerank(addr: SocketAddr) -> serde_json::Value {
    let body = r#"{
      "model":"Kreflux-Reward-9B",
      "query":"How can I return a sorted copy of a Python list called values without changing the original?",
      "documents":[
        "Call sorted(values). It returns a new list and leaves values unchanged.",
        "Call values.sort(). It sorts the original list in place."
      ],
      "top_n":2
    }"#;
    let (status, value) = post_rerank_body(addr, body);
    assert_eq!(status, 200, "body={value}");
    value
}

fn server_rejects_early(gguf: &Path, extra: &[&str]) -> Output {
    let log = std::env::temp_dir().join(format!(
        "kreflux-server-reject-{}-{}.log",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let stderr = std::fs::File::create(&log).expect("create server log");
    let port = pick_free_port();
    let mut child = Command::new(env!("CARGO_BIN_EXE_rust-model-server"))
        .args([
            "--model",
            gguf.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "--threads",
            "4",
        ])
        .args(extra)
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr))
        .spawn()
        .expect("spawn rust-model-server");
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll server") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("server did not reject {extra:?} within 15s");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let stderr = std::fs::read(&log).expect("read server log");
    let _ = std::fs::remove_file(&log);
    Output {
        status,
        stdout: Vec::new(),
        stderr,
    }
}

#[test]
fn cli_and_http_rank_the_same_answer() {
    let Some(gguf) = model_path() else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_GGUF to enable CLI/HTTP checks");
        return;
    };
    let cli = run_cli(&gguf);
    assert_eq!(cli.len(), 2);
    assert_eq!(cli[0].0, 0, "sorted(values) should rank first in CLI");
    let cli_by_index: Vec<f32> = (0..2)
        .map(|index| cli.iter().find(|(idx, _)| *idx == index).unwrap().1)
        .collect();

    let server = spawn_server(&gguf);
    let response = post_rerank(server.addr);
    let results = response["results"].as_array().expect("results array");
    assert_eq!(results.len(), 2);
    assert_eq!(results[0]["index"].as_u64(), Some(0));
    let http_by_index: Vec<f32> = (0..2)
        .map(|index| {
            results
                .iter()
                .find(|item| item["index"].as_u64() == Some(index as u64))
                .unwrap()["relevance_score"]
                .as_f64()
                .unwrap() as f32
        })
        .collect();
    for index in 0..2 {
        assert!(
            (cli_by_index[index] - http_by_index[index]).abs() <= 1e-5,
            "entry mismatch at {index}: CLI={} HTTP={}",
            cli_by_index[index],
            http_by_index[index]
        );
    }
    let repeated = post_rerank(server.addr);
    let repeated_results = repeated["results"].as_array().expect("results array");
    for index in 0..2 {
        let repeated_score = repeated_results
            .iter()
            .find(|item| item["index"].as_u64() == Some(index as u64))
            .unwrap()["relevance_score"]
            .as_f64()
            .unwrap() as f32;
        assert!(
            (http_by_index[index] - repeated_score).abs() <= 1e-5,
            "resident session changed score {index}: first={} repeated={repeated_score}",
            http_by_index[index]
        );
    }

    let (status, body) = post_rerank_body(
        server.addr,
        r#"{
          "query":"prompt",
          "documents":["response"],
          "instruction":"use a rubric"
        }"#,
    );
    assert_eq!(status, 400, "instruction response: {body}");
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("instruction"),
        "body={body}"
    );
    let (status, body) = post_rerank_body(
        server.addr,
        r#"{
          "query":"prompt",
          "documents":["response"],
          "thinking":true
        }"#,
    );
    assert_eq!(status, 400, "thinking response: {body}");
    assert!(
        body["error"]
            .as_str()
            .unwrap_or_default()
            .contains("thinking"),
        "body={body}"
    );
}

#[test]
fn cli_rejects_instruction_and_thinking_that_the_checkpoint_cannot_apply() {
    let Some(gguf) = model_path() else {
        eprintln!("skipping: set RMI_KREFLUX_REWARD_GGUF to enable CLI/HTTP checks");
        return;
    };
    let instruction = run_cli_raw(&gguf, &["--rerank-instruction", "use a rubric"]);
    assert!(!instruction.status.success());
    assert!(
        String::from_utf8_lossy(&instruction.stderr).contains("--rerank-instruction"),
        "stderr={}",
        String::from_utf8_lossy(&instruction.stderr)
    );
    let thinking = run_cli_raw(&gguf, &["--thinking"]);
    assert!(!thinking.status.success());
    assert!(
        String::from_utf8_lossy(&thinking.stderr).contains("--thinking"),
        "stderr={}",
        String::from_utf8_lossy(&thinking.stderr)
    );
    let mmproj = run_cli_raw(&gguf, &["--mmproj", "/definitely/missing-vision.gguf"]);
    assert!(!mmproj.status.success());
    assert!(
        String::from_utf8_lossy(&mmproj.stderr).contains("does not accept --mmproj"),
        "stderr={}",
        String::from_utf8_lossy(&mmproj.stderr)
    );
    let jev = run_cli_generic(
        &gguf,
        &[
            "--jev",
            "--jev-context",
            "prompt",
            "--jev-question",
            "question",
            "--jev-option",
            "A",
            "--jev-option",
            "B",
        ],
    );
    assert!(!jev.status.success());
    assert!(
        String::from_utf8_lossy(&jev.stderr).contains("JEV is unsupported"),
        "stderr={}",
        String::from_utf8_lossy(&jev.stderr)
    );
    let embedding = run_cli_generic(&gguf, &["--embedding"]);
    assert!(!embedding.status.success());
    assert!(
        String::from_utf8_lossy(&embedding.stderr).contains("--embedding"),
        "stderr={}",
        String::from_utf8_lossy(&embedding.stderr)
    );
    let kv = run_cli_raw(&gguf, &["--kv-cache", "f16"]);
    assert!(!kv.status.success());
    assert!(
        String::from_utf8_lossy(&kv.stderr).contains("--kv-cache f32"),
        "stderr={}",
        String::from_utf8_lossy(&kv.stderr)
    );

    let server = server_rejects_early(&gguf, &["--thinking"]);
    assert_eq!(server.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&server.stderr).contains("--thinking"),
        "stderr={}",
        String::from_utf8_lossy(&server.stderr)
    );
    let server = server_rejects_early(&gguf, &["--embedding"]);
    assert_eq!(server.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&server.stderr).contains("--embedding"),
        "stderr={}",
        String::from_utf8_lossy(&server.stderr)
    );
    let server = server_rejects_early(&gguf, &["--kv-cache", "f16"]);
    assert_eq!(server.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&server.stderr).contains("--kv-cache f32"),
        "stderr={}",
        String::from_utf8_lossy(&server.stderr)
    );
}
