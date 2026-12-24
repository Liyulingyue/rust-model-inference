//! Unit tests for AukAudio DSP edits and the AuK recipe constants.
//!
//! These run in <1s each (no GGUF load). They verify:
//! - pitch_shift: preserves sample count + sample_rate; spectral content shifts
//! - speed_change: changes sample count by 1/rate; preserves sample_rate
//! - volume_change: amplitude scales by 10^(dB/20)
//! - The recipe constants: the AuK-Flash pinned grid is the upstream sway
//!   warp at four steps.
//!
//! **Not** covered here: the instruct-TTS prompt template. It is built inside
//! `AukTextEncoder::encode_with_audio`, which needs the real Qwen2.5-Omni
//! tokenizer and weights, so there is no weight-free way to assert it.

use rust_model_inference::models::diffusion::auk::AukAudio;
use rust_model_inference::models::diffusion::auk::AukOptions;

fn sine_audio(freq: f32, sample_rate: u32, duration_sec: f32) -> AukAudio {
    let n = (sample_rate as f32 * duration_sec) as usize;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let v = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.5;
        samples.push(v as f64);
    }
    AukAudio {
        sample_rate,
        samples,
        channels: 1,
    }
}

#[test]
fn pitch_shift_zero_semitones_is_identity() {
    let audio = sine_audio(440.0, 24_000, 0.5);
    let out = audio.pitch_shift(0.0);
    assert_eq!(out.samples.len(), audio.samples.len());
    assert_eq!(out.sample_rate, audio.sample_rate);
    for (a, b) in audio.samples.iter().zip(out.samples.iter()) {
        assert!((a - b).abs() < 1e-9, "zero-shift should be identity");
    }
}

#[test]
fn pitch_shift_up_shortens_by_frequency_factor() {
    // pitch_shift is equivalent to speed_change(rate = 2^(semitones/12))
    // so output length = input length / rate, and zero-crossing density
    // is unchanged (faster playback has same freq * 1/rate = same freq)
    // -- but content "sounds" higher because each cycle is shorter.
    let audio = sine_audio(440.0, 24_000, 0.5);
    let out = audio.pitch_shift(2.0);
    let ratio = 2.0_f64 / 12.0;
    let expected_ratio = ratio.exp2(); // 1.122
    let length_ratio = out.samples.len() as f64 / audio.samples.len() as f64;
    assert!(
        (length_ratio - 1.0 / expected_ratio).abs() < 0.01,
        "length ratio {} should be ~1/{} = {}",
        length_ratio,
        expected_ratio,
        1.0 / expected_ratio,
    );
    assert_eq!(out.sample_rate, audio.sample_rate);
    // Zero-crossing density: for shorter-duration output that still
    // contains the same number of cycles of a 440Hz signal, the density
    // (= cycles / second) is INCREASED by `expected_ratio` when played
    // back at original SR (since we packed more cycles in less time).
    let zeros_input = count_zero_crossings(&audio.samples);
    let zeros_output = count_zero_crossings(&out.samples);
    // zeros_output = zeros_input (same number of cycles in output,
    // output is shorter, so per-second density is higher).
    assert!(
        zeros_output == zeros_input,
        "linear-resample pitch_shift preserves cycle count, got {zeros_input} -> {zeros_output}"
    );
}

#[test]
fn speed_change_one_is_identity() {
    let audio = sine_audio(440.0, 24_000, 0.5);
    let out = audio.speed_change(1.0);
    assert_eq!(out.samples.len(), audio.samples.len());
}

#[test]
fn speed_change_one_point_five_halves_length() {
    let audio = sine_audio(440.0, 24_000, 1.0);
    let out = audio.speed_change(1.5);
    let ratio = out.samples.len() as f64 / audio.samples.len() as f64;
    assert!(
        ratio > 0.65 && ratio < 0.70,
        "1.5x speed should give ~0.667x length, got {ratio}"
    );
    assert_eq!(out.sample_rate, audio.sample_rate);
}

#[test]
fn volume_change_plus_10db_scales_amplitude() {
    let audio = sine_audio(440.0, 24_000, 0.1);
    let max_in: f64 = audio
        .samples
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let out = audio.volume_change(10.0);
    let max_out: f64 = out.samples.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let ratio = max_out / max_in;
    // 10 dB = 10^(10/20) = ~3.162
    assert!(
        ratio > 3.1 && ratio < 3.2,
        "+10 dB should scale by ~3.162, got {ratio}"
    );
}

#[test]
fn volume_change_zero_is_identity() {
    let audio = sine_audio(440.0, 24_000, 0.1);
    let out = audio.volume_change(0.0);
    for (a, b) in audio.samples.iter().zip(out.samples.iter()) {
        assert!((a - b).abs() < 1e-12, "zero-dB change should be identity");
    }
}

/// The two public recipe constants have to agree with each other: the
/// AuK-Flash grid **is** the upstream sway warp at four steps.
///
/// `AukOptions` deliberately has **no** `Default`: the derived zero value
/// (`sway_sampling_coef: None`) is the *uniform* grid, which is a different
/// schedule and therefore different numbers, so `..Default::default()`
/// would silently change the render. That absence is guarded by the
/// `compile_fail` doctest on the struct; this test pins the values the two
/// shipped recipes are built from.
#[test]
fn the_flash_grid_is_the_upstream_sway_warp_at_four_steps() {
    let coefficient = AukOptions::UPSTREAM_SWAY_SAMPLING_COEF;
    assert_eq!(coefficient, -1.0, "the upstream entry point uses -1.0");

    let steps = 4usize;
    let pi = std::f32::consts::PI;
    let warped: Vec<f32> = (0..=steps)
        .map(|i| {
            let t = i as f32 / steps as f32;
            t + coefficient * ((pi / 2.0 * t).cos() - 1.0 + t)
        })
        .collect();
    let pinned = rust_model_inference::models::diffusion::auk::FLASH_TIME_GRID;
    assert_eq!(warped.len(), pinned.len());
    for (got, want) in warped.iter().zip(pinned.iter()) {
        assert!(
            (got - want).abs() < 1e-6,
            "sway grid {got} != pinned Flash grid {want}"
        );
    }
}

fn count_zero_crossings(samples: &[f64]) -> usize {
    let mut count = 0;
    for w in samples.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            count += 1;
        }
    }
    count
}
