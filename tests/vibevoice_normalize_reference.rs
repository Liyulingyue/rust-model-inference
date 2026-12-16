//! VibeVoice ASR audio level normalization parity test.
//!
//! The upstream `VibeVoiceASRProcessor` normalizes the audio level when the
//! checkpoint's `preprocessor_config.json` asks for it. The streaming
//! checkpoints publish `normalize_audio: false`; the offline checkpoint ships
//! no `preprocessor_config.json`, so the processor's default of `true`
//! applies to it.
//!
//! This compares the Rust normalization against the upstream processor's own
//! output (tools/oracle/vibevoice/vibevoice_normalize_oracle.py). The two
//! must agree to f32 rounding.
//!
//! Skips when the oracle dump is absent, so CI without the checkpoint stays
//! green.

use std::path::PathBuf;

fn oracle_path() -> PathBuf {
    std::env::var_os("VIBEVOICE_NORMALIZE_ORACLE")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/vv-normalize/upstream.f32"))
}

fn rust_path() -> PathBuf {
    std::env::var_os("VIBEVOICE_NORMALIZE_RUST")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/vv-normalize/rust.f32"))
}

fn read_f32(path: &PathBuf) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|error| {
        panic!("{}: {error}", path.display());
    });
    assert_eq!(bytes.len() % 4, 0, "{} is not an f32 dump", path.display());
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

#[test]
fn level_normalization_matches_the_upstream_processor() {
    let upstream = oracle_path();
    let rust = rust_path();
    if !upstream.is_file() || !rust.is_file() {
        eprintln!(
            "skipping: normalization dumps not found ({}; {})",
            upstream.display(),
            rust.display()
        );
        return;
    }
    let expected = read_f32(&upstream);
    let actual = read_f32(&rust);
    assert_eq!(
        actual.len(),
        expected.len(),
        "normalized audio length mismatch"
    );

    let mut max_abs = 0.0f32;
    let mut sum_sq_diff = 0.0f64;
    let mut sum_sq_expected = 0.0f64;
    for (index, (&value, &reference)) in actual.iter().zip(&expected).enumerate() {
        assert!(value.is_finite(), "sample {index} is not finite");
        assert!(
            reference.is_finite(),
            "reference sample {index} is not finite"
        );
        let difference = (value - reference).abs();
        if difference > max_abs {
            max_abs = difference;
        }
        sum_sq_diff += f64::from(difference) * f64::from(difference);
        sum_sq_expected += f64::from(reference) * f64::from(reference);
    }
    let nrmse = (sum_sq_diff / sum_sq_expected.max(f64::MIN_POSITIVE)).sqrt();
    // The upstream computes the level in float64 and casts down; the Rust
    // does the same, so the two agree to f32 rounding.
    assert!(
        max_abs <= 1e-6,
        "normalized audio max_abs {max_abs} exceeds 1e-6"
    );
    assert!(nrmse <= 1e-6, "normalized audio NRMSE {nrmse} exceeds 1e-6");
    eprintln!(
        "level normalization matches the upstream processor: max_abs {max_abs:.3e}, \
         nrmse {nrmse:.3e} over {} samples",
        actual.len()
    );
}
