use std::process::Command;

#[test]
fn native_svg_dispatch_validates_the_task_and_config() {
    let root = std::env::temp_dir().join(format!("rmi-unlimited-svg-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(
        root.join("config.json"),
        r#"{"model_type":"deepseek_vl_v2","architectures":["UnlimitedSVGForCausalLM","DeepseekOCRForCausalLM"]}"#,
    )
    .unwrap();
    for (flags, expected) in [
        (&[][..], "requires --image"),
        (
            &["--image", "input.png", "--embedding"][..],
            "image vectorization",
        ),
        (&["--image", "input.png", "--kv-cache", "f16"][..], "F32 KV"),
        (
            &["--image", "input.png", "--max-tokens", "abc"][..],
            "--max-tokens requires a positive integer",
        ),
        (
            &["--image", "input.png", "--n-gen", "abc"][..],
            "--n-gen requires a positive integer",
        ),
        (
            &["--image", "input.png", "--max-tokens"][..],
            "--max-tokens requires a positive integer",
        ),
        (
            &["--image", "input.png", "--max-context", "abc"][..],
            "--max-context requires a positive integer",
        ),
        (
            &["--image", "input.png", "--max-context"][..],
            "--max-context requires a positive integer",
        ),
        (
            &["--image", "input.png", "--max-context", "0"][..],
            "--max-context requires a positive integer",
        ),
        (
            &["--image", "input.png", "--max-tokens", "0"][..],
            "--max-tokens requires a positive integer",
        ),
        (
            &["--image", "input.png", "--n-gen", "0"][..],
            "--n-gen requires a positive integer",
        ),
        (
            &[
                "--image",
                "input.png",
                "--max-tokens",
                "8",
                "--max-context",
                "8192",
            ][..],
            "Unlimited-SVG config",
        ),
        (&["--image", "input.png"][..], "Unlimited-SVG config"),
        (&["--serve"][..], "Unlimited-SVG config"),
        (
            &["--serve", "--max-context", "abc"][..],
            "--max-context requires a positive integer",
        ),
    ] {
        // A missing budget must leave the following --model option intact.
        let output = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
            .args(flags)
            .args(["--model", root.to_str().unwrap()])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && stderr.contains(expected),
            "{flags:?}: {stderr}"
        );
    }
    std::fs::remove_dir_all(root).unwrap();
}
