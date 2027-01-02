use rust_model_inference::models::{d3_nano, d3_turbo};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn d3_1_nano_directory_is_explicit_and_cli_validates_before_loading() {
    let root = std::env::temp_dir().join(format!("d3-nano-cli-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("config.json"),
        r#"{"model_type":"qwen3_5","text_config":{"hidden_size":2048,"num_hidden_layers":24}}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("decision_config.json"),
        r#"{"format_id":"d3-code-readout-v1","attention_mode":"prefix_bidir","base_model":"Qwen/Qwen3.5-2B","systemone":null}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("MODEL_MANIFEST.json"),
        r#"{"model_name":"d3.1-nano","repo_id":"vllm-sr/d3.1-nano"}"#,
    )
    .unwrap();

    assert!(d3_nano::matches_model(&root));
    assert!(!d3_turbo::matches_model(&root));

    let mut child = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args([
            "--model",
            root.to_str().unwrap(),
            "--system-one-request",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"state":"hello","questions":{}}"#)
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("questions must be a nonempty"), "{error}");

    std::fs::write(
        root.join("decision_config.json"),
        r#"{"format_id":"d3-code-readout-v1","attention_mode":"prefix_bidir","base_model":"custom/model","systemone":null}"#,
    )
    .unwrap();
    assert!(!d3_turbo::matches_model(&root));
    let mut child = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .args([
            "--model",
            root.to_str().unwrap(),
            "--system-one-request",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            br#"{"state":"hello","questions":{"q":{"type":"noul","instructions":"Is it true?"}}}"#,
        )
        .unwrap();
    let output = child.wait_with_output().unwrap();
    std::fs::remove_dir_all(root).unwrap();
    assert!(!output.status.success());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("d3_nano"), "{error}");
}
