use std::{fs, path::Path, process::Command};

fn write_text_header(path: &Path, arch: &str) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    let key = b"general.architecture";
    bytes.extend((key.len() as u64).to_le_bytes());
    bytes.extend(key);
    bytes.extend(8u32.to_le_bytes());
    bytes.extend((arch.len() as u64).to_le_bytes());
    bytes.extend(arch.as_bytes());
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    fs::write(path, bytes).unwrap();
}

#[test]
fn server_validates_template_text_flags_before_upscale_dispatch() {
    let model = std::env::temp_dir().join(format!(
        "rmi-template-text-server-routing-{}.gguf",
        std::process::id()
    ));
    write_text_header(&model, "minicpm5_moe");
    let output = Command::new(env!("CARGO_BIN_EXE_rust-model-server"))
        .arg("--model")
        .arg(&model)
        .arg("--image-upscale")
        .output()
        .unwrap();
    fs::remove_file(model).unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr
            .contains("Architecture minicpm5_moe does not support --image-upscale in server mode"),
        "{stderr}"
    );
}

#[test]
fn early_cli_modes_validate_before_template_text_dispatch() {
    let model = std::env::temp_dir().join(format!(
        "rmi-template-text-cli-routing-{}.gguf",
        std::process::id()
    ));
    write_text_header(&model, "minicpm5_moe");
    let results = [
        (
            ["--image-upscale"].as_slice(),
            "--image-upscale requires --image and --out <image.png>",
        ),
        (
            ["--preview-dir", "frames"].as_slice(),
            "--preview-dir requires a Tessera image model",
        ),
        (
            [].as_slice(),
            "Architecture minicpm5_moe requires a nonempty --prompt",
        ),
    ]
    .map(|(flags, expected)| {
        let output = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
            .arg("--model")
            .arg(&model)
            .args(flags)
            .output()
            .unwrap();
        (flags, expected, output)
    });
    fs::remove_file(model).unwrap();
    for (flags, expected, output) in results {
        assert!(!output.status.success(), "{flags:?} succeeded");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{flags:?}: {stderr}");
    }
}

#[test]
fn direct_text_decoders_reject_overrides_before_inference_or_reading_stdin() {
    let model = std::env::temp_dir().join(format!(
        "rmi-direct-text-sampling-{}.gguf",
        std::process::id()
    ));
    // A header is sufficient. No weights, tokenizer or interactive prompt
    // should be needed to report a flag the selected decoder cannot use.
    for (arch, mode, flag, value) in [
        ("qwen3", &["--prompt", "x"][..], "--seed", "0"),
        ("llama", &["--prompt", "x", "--bench"], "--seed", "42"),
        ("qwen3", &["--prompt", "x", "--profile"], "--top-k", "0"),
        ("qwen3vl", &["--prompt", "x"], "--seed", "1"),
        (
            "qwen3vl",
            &["--prompt", "x", "--mmproj", "unused.gguf"],
            "--seed",
            "1",
        ),
        (
            "qwen35",
            &["--prompt", "x", "--image", "unused.png"],
            "--seed",
            "1",
        ),
        ("gemma4", &["--prompt", "x"], "--seed", "1"),
        ("qwen35", &["--prompt", "x"], "--top-p", "1"),
        ("qwen35", &[], "--seed", "1"),
        ("lfm2", &[], "--seed", "1"),
    ] {
        write_text_header(&model, arch);
        let output = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
            .arg("--model")
            .arg(&model)
            .args(mode)
            .args([flag, value])
            .output()
            .unwrap();
        fs::remove_file(&model).unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{arch} {mode:?} accepted {flag}");
        assert!(
            stderr.contains(&format!("{flag} is not supported by {arch}")),
            "{arch} {mode:?} {flag}: {stderr}"
        );
        assert!(output.stdout.is_empty());
    }
}
