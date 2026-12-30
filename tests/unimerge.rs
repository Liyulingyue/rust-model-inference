//! Run the Q8_0 image check with UNIMERGE_Q8_DIR pointing at the converter output.
use rust_model_inference::app::cli::{validate_unimerge_options, CliOptions};
use rust_model_inference::models::{hybrid::HybridTextModel, unimerge};
use rust_model_inference::{MetaValue, TensorInfo, TensorSource};
use std::{env, path::PathBuf, process::Command};

const NAME: &str = "UniMerge-Qwen3.5-2B-DomainMix-16in1";

struct Header(MetaValue, MetaValue);

impl TensorSource for Header {
    fn metadata(&self, key: &str) -> Option<&MetaValue> {
        match key {
            "general.architecture" => Some(&self.0),
            "general.name" => Some(&self.1),
            _ => None,
        }
    }
    fn tensor_info(&self, _: &str) -> Option<&TensorInfo> {
        None
    }
    fn tensor_slice(&self, _: &str) -> Option<&[u8]> {
        None
    }
}

#[test]
fn shared_architecture_keeps_checkpoint_specific_guards() {
    let mut source = Header(
        MetaValue::String("qwen35".into()),
        MetaValue::String(NAME.into()),
    );
    assert!(unimerge::is_model(&source));
    let error = validate_unimerge_options(&CliOptions::default(), &source).unwrap_err();
    assert!(error.contains("tokenizer.chat_template"), "{error}");
    let error = HybridTextModel::from_source(&source).err().unwrap();
    assert!(
        error.contains("UniMerge decoder requires qwen35.embedding_length"),
        "{error}"
    );

    source.1 = MetaValue::String("Qwen3.5-2B".into());
    assert!(!unimerge::is_model(&source));
}

#[test]
fn image_jev_scores_red_with_the_matching_projector() {
    let configured = env::var_os("UNIMERGE_Q8_DIR");
    let dir = configured.as_ref().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(NAME)
            .join("gguf/q8_0")
    });
    let model = dir.join(format!("{NAME}-q8_0.gguf"));
    let projector = dir.join(format!("mmproj-{NAME}-q8_0.gguf"));
    if configured.is_none() && !model.exists() && !projector.exists() {
        eprintln!("skipping UniMerge image JEV: missing {}", dir.display());
        return;
    }
    let image = env::temp_dir().join(format!("unimerge-red-{}.png", std::process::id()));
    image::RgbImage::from_pixel(64, 64, image::Rgb([255, 0, 0]))
        .save(&image)
        .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_rust-model-inference"))
        .arg("--model")
        .arg(model)
        .arg("--mmproj")
        .arg(projector)
        .arg("--image")
        .arg(&image)
        .args([
            "--compute",
            "cpu",
            "--threads",
            "4",
            "--max-context",
            "512",
            "--no-thinking",
        ])
        .args(["--jev", "--jev-context", "Red", "--jev-question", "Color?"])
        .args([
            "--jev-option",
            "Red",
            "--jev-option",
            "Blue",
            "--jev-positive",
            "A",
            "--jev-output",
            "json",
        ])
        .output();
    std::fs::remove_file(image).unwrap();
    let output = result.unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let score: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(score["choice"], "A", "{score}");
    // CPU reference from tools/oracle/unimerge/matrix.tsv, with the same JEV tolerance.
    let red = score["probabilities"]["A"].as_f64().unwrap();
    let blue = score["probabilities"]["B"].as_f64().unwrap();
    assert!((red - 0.9999994).abs() <= 1e-4, "{score}");
    assert!((red + blue - 1.0).abs() < 1e-5);
}
