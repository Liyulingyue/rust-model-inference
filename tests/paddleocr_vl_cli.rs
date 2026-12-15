use std::path::PathBuf;
use std::process::Command;

struct Checkpoint(PathBuf);

impl Checkpoint {
    fn incomplete() -> Self {
        let path = std::env::temp_dir().join(format!("rmi-paddleocr-vl-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("config.json"), r#"{"model_type":"paddleocr_vl"}"#).unwrap();
        Self(path)
    }

    fn check(&self, binary: &str, flags: &[&str], message: &str) {
        let output = Command::new(binary)
            .arg("--model")
            .arg(&self.0)
            .args(flags)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{flags:?}");
        assert!(stderr.contains(message), "{flags:?}: {stderr}");
    }
}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn checks_modes_and_precision_before_loading_weights() {
    let checkpoint = Checkpoint::incomplete();
    let cli = env!("CARGO_BIN_EXE_rust-model-inference");
    let server = env!("CARGO_BIN_EXE_rust-model-server");
    for (flags, error) in [
        (&[][..], "requires --image"),
        (&["--image-upscale"][..], "does not support --image-upscale"),
        (&["--mmproj", "other.gguf"][..], "does not support --mmproj"),
        (
            &["--max-tokens", "0"][..],
            "--max-tokens requires a positive integer",
        ),
        (&["--kv-cache", "f16"][..], "uses F32 KV"),
        (&["--temperature", "0.25"][..], "requires greedy decoding"),
        (
            &["--jev", "--jev-multi"][..],
            "does not support --jev-multi",
        ),
        (&["--temp"][..], "Missing value for --temp"),
    ] {
        checkpoint.check(cli, flags, error);
    }
    checkpoint.check(
        server,
        &["--image", "missing.png"],
        "does not support --image",
    );
    checkpoint.check(server, &["--kv-cache", "f16"], "uses F32 KV");
    for (binary, flags) in [(server, &[][..]), (cli, &["--serve"][..])] {
        checkpoint.check(binary, flags, "preprocessor_config.json");
    }
    #[cfg(not(feature = "vulkan"))]
    {
        checkpoint.check(
            cli,
            &["--image", "-", "--compute", "vulkan"],
            "--features vulkan",
        );
        checkpoint.check(server, &["--compute", "vulkan"], "--features vulkan");
    }
}
