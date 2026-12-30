//! VoxLock parity harness: compare Rust CLI isolation against the ONNX v2 Oracle.
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn read_pcm16(path: &PathBuf) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    let mut pos = 12usize;
    let mut data = Vec::new();
    while pos + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let kind = &bytes[pos..pos + 4];
        if kind == b"data" {
            data = bytes[pos + 8..pos + 8 + size]
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes(b.try_into().unwrap()) as f32 / 32768.0)
                .collect();
            break;
        }
        pos += 8 + size + size % 2;
    }
    data
}

fn metrics(a: &[f32], b: &[f32]) -> (f32, f32, f32) {
    let n = a.len().min(b.len());
    let max_abs = a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let rmse = (a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        / n as f32)
        .sqrt();
    let dot = a[..n].iter().zip(&b[..n]).map(|(x, y)| x * y).sum::<f32>();
    let na = a[..n].iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b[..n].iter().map(|x| x * x).sum::<f32>().sqrt();
    (max_abs, rmse, dot / (na * nb).max(1e-12))
}

fn main() {
    let bin = env::var("RMI_BIN").unwrap();
    let model = env::var("RMI_MODEL").unwrap();
    let input = PathBuf::from(env::var("RMI_INPUT").unwrap());
    let oracle = PathBuf::from(env::var("RMI_ORACLE").unwrap());
    let out = PathBuf::from(env::var("RMI_OUT").unwrap());
    let status = Command::new(&bin)
        .args(["--enhance", "--model", &model, "--audio"])
        .arg(&input)
        .arg("--out")
        .arg(&out)
        .arg("--overwrite")
        .status()
        .unwrap();
    assert!(status.success(), "CLI failed");
    let (max_abs, rmse, cos) = metrics(&read_pcm16(&oracle), &read_pcm16(&out));
    println!("{max_abs:.6} {rmse:.6} {cos:.6}");
}
