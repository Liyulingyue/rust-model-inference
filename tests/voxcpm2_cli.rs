use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

/// GGUF with only the architecture and no weights. A schema or task error
/// must be reported before the backend attempts to load its bundled weights.
struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let mut gguf = b"GGUF".to_vec();
        gguf.extend(3u32.to_le_bytes());
        gguf.extend(0u64.to_le_bytes());
        gguf.extend(1u64.to_le_bytes());
        push_string(&mut gguf, "general.architecture");
        gguf.extend(8u32.to_le_bytes()); // GGUF string.
        push_string(&mut gguf, "voxcpm2");
        gguf.resize(gguf.len().next_multiple_of(32), 0);
        Self::write("gguf", &gguf)
    }

    fn write(ext: &str, bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rmi-voxcpm2-{}-{}.{ext}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&path, bytes).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn push_string(bytes: &mut Vec<u8>, string: &str) {
    bytes.extend((string.len() as u64).to_le_bytes());
    bytes.extend(string.as_bytes());
}

fn run(binary: &str, model: &Path, args: &[&str]) -> Output {
    Command::new(binary)
        .arg("--model")
        .arg(model)
        .args(args)
        .output()
        .unwrap()
}

fn fails_with(output: Output, expected: &str) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{output:?}");
    assert!(
        stderr.contains(expected),
        "expected {expected:?}, got {stderr}"
    );
}

#[test]
fn voxcpm2_is_selected_without_a_projector_in_both_programs() {
    let fixture = Fixture::new();
    fails_with(
        run(
            env!("CARGO_BIN_EXE_rust-model-inference"),
            &fixture.0,
            &["--tts", "--prompt", "Hello.", "--out", "unused.wav"],
        ),
        "Missing string metadata: voxcpm2.config.json",
    );
    fails_with(
        run(
            env!("CARGO_BIN_EXE_rust-model-server"),
            &fixture.0,
            &["--tts"],
        ),
        "Missing string metadata: voxcpm2.config.json",
    );
}

#[test]
fn speech_only_arch_does_not_fall_through_to_other_tasks() {
    let fixture = Fixture::new();
    for binary in [
        env!("CARGO_BIN_EXE_rust-model-inference"),
        env!("CARGO_BIN_EXE_rust-model-server"),
    ] {
        fails_with(run(binary, &fixture.0, &[]), "VoxCPM2 requires --tts");
    }
    fails_with(
        run(
            env!("CARGO_BIN_EXE_rust-model-inference"),
            &fixture.0,
            &[
                "--tts",
                "--prompt",
                "Hello.",
                "--out",
                "unused.wav",
                "--jev",
            ],
        ),
        "VoxCPM2 --tts does not support --jev",
    );
    fails_with(
        run(
            env!("CARGO_BIN_EXE_rust-model-inference"),
            &fixture.0,
            &[
                "--tts",
                "--prompt",
                "Hello.",
                "--out",
                "unused.wav",
                "--ref-text",
                "hello",
            ],
        ),
        "--ref-text requires --ref-audio",
    );
}

#[test]
fn bad_budgets_and_conflicting_devices_never_load_weights() {
    let fixture = Fixture::new();
    for (args, expected) in [
        (&["--max-tokens", "junk"][..], "--max-tokens"),
        (&["--max-tokens", "0"], "--max-tokens"),
        (&["--steps", "0"], "steps"),
        (&["--seed", "-1"], "--seed"),
        (&["--cfg-scale", "NaN"], "cfg_scale"),
        (&["--threads", "bad"], "--threads"),
        (&["--compute", "cpu", "--gpu"], "cannot be combined"),
        (&["--kv-cache", "f16"], "--kv-cache"),
        (&["--image-upscale"], "--image-upscale"),
        (&["--mmproj", "other.gguf"], "--mmproj"),
    ] {
        let mut cli = vec!["--tts", "--prompt", "Hi", "--out", "unused.wav"];
        cli.extend_from_slice(args);
        fails_with(
            run(env!("CARGO_BIN_EXE_rust-model-inference"), &fixture.0, &cli),
            expected,
        );
        let mut server = vec!["--tts"];
        server.extend_from_slice(args);
        fails_with(
            run(env!("CARGO_BIN_EXE_rust-model-server"), &fixture.0, &server),
            expected,
        );
    }
}

#[test]
fn oversized_or_blank_content_never_loads_weights() {
    const BIN: &str = env!("CARGO_BIN_EXE_rust-model-inference");
    let model = Fixture::new();
    let text = "x".repeat(16_385);
    fails_with(
        run(
            BIN,
            &model.0,
            &["--tts", "--prompt", &text, "--out", "unused.wav"],
        ),
        "at most 16384 UTF-8 bytes",
    );

    let file = Fixture::write("txt", text.as_bytes());
    fails_with(
        run(
            BIN,
            &model.0,
            &[
                "--tts",
                "--input",
                file.0.to_str().unwrap(),
                "--out",
                "unused.wav",
            ],
        ),
        "at most 16384 UTF-8 bytes",
    );

    fails_with(
        run(
            BIN,
            &model.0,
            &[
                "--tts",
                "--prompt",
                "Hi.",
                "--instruction",
                " ",
                "--out",
                "unused.wav",
            ],
        ),
        "instruction is blank or too long",
    );

    let wav = rust_model_inference::format::wav::encode_wav_pcm16_channels(
        &vec![0.0; 30 * 16_000 + 1],
        16_000,
        1,
    )
    .unwrap();
    let audio = Fixture::write("wav", &wav);
    fails_with(
        run(
            BIN,
            &model.0,
            &[
                "--tts",
                "--prompt",
                "Hi.",
                "--reference",
                audio.0.to_str().unwrap(),
                "--out",
                "unused.wav",
            ],
        ),
        "conditioning WAV must be at most 30 seconds",
    );
}
