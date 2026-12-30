//! Hardware test for Nanbeige4.3-3B on the Vulkan device.
//!
//! Nanbeige is a dense Llama with one twist: the same physical weights run
//! twice, so the model has 22 weight sets but 44 logical layers, each with
//! its own KV slot, and the residual stream is RMS-normalised between the
//! two loops. The device path therefore has to
//!
//! * bind the 22 weight sets once and repeat them over the 44 logical
//!   layers (the weights are read once per loop, not once per layer), and
//! * keep a KV slot per *logical* layer, and
//! * apply the inter-loop RMSNorm on the device, so the next loop reads a
//!   normalised residual stream.
//!
//! # Why the gate is an error bound and not bit-exactness
//!
//! The device path is not bit-exact with the host, and it is not supposed
//! to be: quantization is lossy anyway, so a different accumulation order
//! is a different rounding, not a different answer. That is the criterion
//! every device path in this repository is held to
//! (`docs/develop/VULKAN.md`, `docs/develop/UNIFIED_COMPUTE_VALIDATION.md`).
//! Bit-exactness is the tool for *diagnosis* -- bisecting the two
//! implementations down to the first diverging tensor -- not the criterion
//! for *acceptance* (`docs/develop/GGML_PARITY_BOUNDARY.md`).
//!
//! The functional gate is the stronger of the two: the device path has to
//! pick the same top-1 token as the host.
//!
//! # Why the bound is 12%
//!
//! Measured on an Intel Meteor Lake iGPU (2026-12-19), Nanbeige4.3-3B
//! Q8_0, F16 KV, a 37-token prompt and 32 greedy steps:
//!
//! | comparison | relative L2 (worst) |
//! | --- | --- |
//! | device vs host | 8.2e-2 |
//! | **host F32 KV vs host F16 KV** | **5.2e-2** |
//!
//! The second row is the reference the first one has to be read against:
//! the host's own two KV formats are that far apart on the same fixture,
//! because the F16 cache rounds the keys and values and runs its attention
//! in F16, and 44 logical layers amplify the rounding. The device stores
//! the same F16-rounded keys and values, but sums its attention dots in
//! F32 and in a different order -- so it sits on the more precise side,
//! and its distance from the host is the size of the distance the host is
//! from itself. The gate is 12% -- above the measured 8.2%, in the same
//! league as the 8% the Nemotron device path uses
//! (`tests/nemotron3_nano_30b_device.rs`).
//!
//! # Why the prefill lengths matter
//!
//! One token cannot see a broken loop: with a single cached token the
//! softmax probability is 1, so the attention output is the value vector
//! alone. The second token is the first one where the KV of two logical
//! layers meet, and the second loop only runs once the first loop has
//! written its KV. The test therefore walks one, two and three tokens
//! before the longer fixture.
//!
//! The GGUF is not checked in; set `RMI_NANBEIGE_MODEL` to the
//! `Nanbeige4.3-3B-Q8_0.gguf` path.

use rust_model_inference::core::tensor::TensorSource;
use rust_model_inference::core::tokenizer::{load_tokenizer, EncodeOptions};
use rust_model_inference::GGUFLoader;
use std::path::PathBuf;
use std::sync::Arc;

/// The relative bound the device path has to stay inside.
///
/// The device's quantized dots sum in a different order than the host's,
/// and 44 logical layers amplify the difference. The gate leaves room for
/// the measured 8.2% without letting a real regression through.
const LOGIT_TOLERANCE: f64 = 0.12;

/// The bound this run is held to: zero when `RMI_NANBEIGE_DEVICE_EXACT`
/// is set.
fn logit_tolerance() -> f64 {
    if std::env::var_os("RMI_NANBEIGE_DEVICE_EXACT").is_some() {
        0.0
    } else {
        LOGIT_TOLERANCE
    }
}

fn source() -> Option<Arc<dyn TensorSource>> {
    let path = PathBuf::from(std::env::var_os("RMI_NANBEIGE_MODEL")?);
    if !path.exists() {
        return None;
    }
    Some(Arc::new(
        GGUFLoader::from_file(path).expect("open the Nanbeige GGUF"),
    ))
}

#[cfg(feature = "vulkan")]
fn assert_numerically_aligned(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len());
    let (mut diff, mut reference, mut max_abs, mut scale) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logits");
        let delta = f64::from(a) - f64::from(b);
        diff += delta * delta;
        reference += f64::from(b) * f64::from(b);
        max_abs = max_abs.max(delta.abs());
        scale = scale.max(f64::from(b).abs());
    }
    let l2 = (diff / reference.max(f64::MIN_POSITIVE)).sqrt();
    let scaled_max_abs = max_abs / scale.max(f64::MIN_POSITIVE);
    let tolerance = logit_tolerance();
    eprintln!(
        "{label}: relative_l2={l2:.6e} scaled_max_abs={scaled_max_abs:.6e} tolerance={tolerance}"
    );
    assert!(
        l2 <= tolerance,
        "{label}: relative L2 {l2} exceeds {tolerance}"
    );
    assert!(
        scaled_max_abs <= tolerance,
        "{label}: scaled max abs {scaled_max_abs} exceeds {tolerance}"
    );
    // The functional gate: the device path has to pick the same token.
    let best = |v: &[f32]| (1..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    assert_eq!(
        best(actual),
        best(expected),
        "{label}: the device path picked a different token"
    );
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires the real Nanbeige GGUF and a hardware Vulkan device"]
fn nanbeige_vulkan_matches_cpu() {
    use rust_model_inference::app::cli::KvFormat;
    use rust_model_inference::compute::ComputePolicy;
    use rust_model_inference::models::llama::trunk::LlamaSession;

    let _device = rust_model_inference::ops::enable_gpu_for_this_thread();
    let source = source().expect("set RMI_NANBEIGE_MODEL to the real GGUF");
    let context = rust_model_inference::ops::get_vulkan_context().expect("a Vulkan device");
    eprintln!("device: {}", context.device_name());

    let mut cpu = LlamaSession::from_source_with_compute(
        source.as_ref(),
        4,
        KvFormat::F16,
        512,
        1,
        ComputePolicy::Cpu,
    )
    .expect("the host session");
    let mut gpu = LlamaSession::from_source_with_compute(
        source.as_ref(),
        4,
        KvFormat::F16,
        512,
        1,
        ComputePolicy::Vulkan,
    )
    .expect("the device session");

    let before = context.compute_stats();
    // The short walk first: one token cannot see the loop, two tokens are
    // the first where two logical layers share a context.
    let mut short: Vec<u32> = Vec::new();
    for step in 0..3 {
        // `Hello` is `[166100, 23877]` for this tokenizer.
        short.push(if step == 0 { 166100 } else { 23877 });
        let expected = {
            // The reference has to stay on the host: with the GPU enabled
            // the host's matmuls would be offloaded to the device, and the
            // comparison would measure the device against itself.
            let _cpu = ComputePolicy::Cpu.enter_legacy_scope();
            cpu.forward_logits_chunked(&short, 1).expect("the host run")
        };
        let actual = gpu
            .forward_logits_chunked(&short, 1)
            .expect("the device run");
        assert_numerically_aligned(&actual, &expected, &format!("short step {step}"));
    }
    // The short walk left three tokens in the context; the long fixture
    // starts from an empty one.
    cpu.reset();
    gpu.reset();

    // The long fixture: a 37-token prompt and 32 greedy steps.
    let tokenizer = load_tokenizer(|k| source.metadata(k).cloned()).unwrap();
    let prompt = tokenizer.encode(
        &"法国的首都是".repeat(12),
        EncodeOptions {
            add_special: true,
            parse_special: true,
        },
    );
    let mut reference = cpu
        .forward_logits_chunked(&prompt, 1)
        .expect("the host run");
    let mut actual = gpu
        .forward_logits_chunked(&prompt, 1)
        .expect("the device run");
    assert_numerically_aligned(&actual, &reference, "prefill");
    for step in 0..32 {
        let best = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32
        };
        let token = best(&reference);
        assert_eq!(
            best(&actual),
            token,
            "the device path picked a different token at step {step}"
        );
        reference = cpu
            .forward_logits_chunked(&[token], 1)
            .expect("the host run");
        actual = gpu
            .forward_logits_chunked(&[token], 1)
            .expect("the device run");
        assert_numerically_aligned(&actual, &reference, &format!("decode {step}"));
    }

    // The KV the device wrote is the host's shadow cache: both hold the
    // F16-rounded keys and values, and they differ by the projection
    // accumulation order.
    if let (
        rust_model_inference::core::scratchpad::KvCache::F16(a),
        rust_model_inference::core::scratchpad::KvCache::F16(b),
    ) = (&cpu.kv_cache, &gpu.kv_cache)
    {
        let av: Vec<f32> =
            a.k.iter()
                .chain(&a.v)
                .map(|&word| rust_model_inference::ops::f16_to_f32(word))
                .collect();
        let bv: Vec<f32> =
            b.k.iter()
                .chain(&b.v)
                .map(|&word| rust_model_inference::ops::f16_to_f32(word))
                .collect();
        assert_numerically_aligned(&bv, &av, "kv");
    }
    assert!(context.compute_stats().since(before).submissions > 0);
}
