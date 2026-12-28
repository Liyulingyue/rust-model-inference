use std::{fs, path::Path, process::Command};

fn write_template_text_header(path: &Path) {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1u64.to_le_bytes());
    let key = b"general.architecture";
    bytes.extend((key.len() as u64).to_le_bytes());
    bytes.extend(key);
    bytes.extend(8u32.to_le_bytes());
    let value = b"minicpm5_moe";
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value);
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    fs::write(path, bytes).unwrap();
}

#[test]
fn server_validates_template_text_flags_before_upscale_dispatch() {
    let model = std::env::temp_dir().join(format!(
        "rmi-template-text-server-routing-{}.gguf",
        std::process::id()
    ));
    write_template_text_header(&model);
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
    write_template_text_header(&model);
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
