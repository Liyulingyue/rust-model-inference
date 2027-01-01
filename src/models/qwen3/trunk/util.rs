//! Helpers shared by [`Qwen3Config`](super::config::Qwen3Config),
//! [`Qwen3Model`](super::weights::Qwen3Model), and
//! [`Qwen3Session`](super::session::Qwen3Session).
//!
//! All functions here are pure: they do not mutate model state and have no
//! hidden dependencies.

pub use crate::core::tensor::load_f32_tensor;
use crate::core::tensor::{GGMLType, TensorSource};

pub fn optional_usize(source: &dyn TensorSource, key: &str) -> Result<Option<usize>, String> {
    let Some(value) = source.metadata(key) else {
        return Ok(None);
    };
    let value = value
        .to_u64()
        .ok_or_else(|| format!("Invalid metadata: {key}"))?;
    usize::try_from(value)
        .map(Some)
        .map_err(|_| format!("{key} does not fit usize"))
}

pub fn checked_session_capacity(
    prompt: usize,
    generation: usize,
    context: usize,
) -> Result<usize, String> {
    let capacity = prompt
        .checked_add(generation)
        .ok_or_else(|| "Session capacity overflow".to_string())?;
    if capacity > context {
        return Err(format!(
            "Session capacity {capacity} exceeds model context {context}"
        ));
    }
    Ok(capacity)
}

pub fn checked_decoder_steps(
    prompt: usize,
    generation: usize,
    context: usize,
) -> Result<usize, String> {
    checked_session_capacity(prompt, generation, context)?
        .checked_sub(1)
        .ok_or_else(|| "Decoder step count underflow".to_string())
}

pub fn checked_generated_position(
    prompt_positions: &[[usize; 4]],
    generated_index: usize,
) -> Result<[usize; 4], String> {
    let last_prompt_position = prompt_positions
        .last()
        .ok_or_else(|| "Cannot generate a position without prompt positions".to_string())?[0];
    let position = last_prompt_position
        .checked_add(1)
        .and_then(|position| position.checked_add(generated_index))
        .ok_or_else(|| "Generated position overflow".to_string())?;
    Ok([position, position, position, 0])
}

pub fn validate_input_shapes(
    token_count: usize,
    embedding_dim: usize,
    position_count: usize,
    embedding_values: Option<usize>,
) -> Result<(), String> {
    if position_count != token_count {
        return Err(format!(
            "Position count {position_count} does not match token count {token_count}"
        ));
    }
    if let Some(values) = embedding_values {
        let expected = token_count
            .checked_mul(embedding_dim)
            .ok_or_else(|| "Input embedding shape overflow".to_string())?;
        if values != expected {
            return Err(format!(
                "Embedding value count {values} does not match expected {expected}"
            ));
        }
    }
    Ok(())
}

/// Delegates to `ops::sampling::greedy_checked` (same first-max tie-break).
pub fn greedy_token(logits: &[f32]) -> Result<u32, String> {
    crate::ops::sampling::greedy_checked(logits)
}

pub fn validate_generation(
    model: &super::weights::Qwen3Model,
    input: &super::forward::Qwen3Input<'_>,
    options: &super::forward::Qwen3GenerateOptions,
) -> Result<(), String> {
    if input.token_ids.is_empty() {
        return Err("Qwen3 prompt must contain at least one token".into());
    }
    if options.max_new_tokens == 0 {
        return Err("Qwen3 generation must request at least one token".into());
    }
    if !options.temperature.is_finite() || options.temperature < 0.0 {
        return Err(format!(
            "Invalid generation temperature: {}",
            options.temperature
        ));
    }
    validate_input_shapes(
        input.token_ids.len(),
        model.config.n_embd,
        input.positions.len(),
        input.embeddings.map(<[f32]>::len),
    )?;
    if let Some(deepstack) = input.deepstack_embeddings {
        let expected = input
            .token_ids
            .len()
            .checked_mul(model.config.n_embd)
            .and_then(|values| values.checked_mul(model.config.n_deepstack_layers))
            .ok_or_else(|| "Deepstack embedding shape overflow".to_string())?;
        if deepstack.len() != expected {
            return Err(format!(
                "Deepstack embedding value count {} does not match expected {expected}",
                deepstack.len()
            ));
        }
    }
    validate_token_ids(input.token_ids, model.config.vocab)?;
    if input
        .embeddings
        .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err("Input embeddings contain NaN or infinity".into());
    }
    if input
        .deepstack_embeddings
        .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err("Deepstack embeddings contain NaN or infinity".into());
    }
    checked_session_capacity(
        input.token_ids.len(),
        options.max_new_tokens,
        model.config.n_ctx,
    )?;
    Ok(())
}

pub(crate) fn validate_token_ids(token_ids: &[u32], vocab: usize) -> Result<(), String> {
    for &token_id in token_ids {
        let token =
            usize::try_from(token_id).map_err(|_| format!("Invalid token ID {token_id}"))?;
        if token >= vocab {
            return Err(format!("Token ID {token_id} exceeds vocabulary {vocab}"));
        }
    }
    Ok(())
}

/// Delegates to the canonical sampler in `ops::sampling` so the qwen3 CLI path
/// and the HTTP adapters cannot drift. Behaviour is unchanged: this used to
/// be a verbatim copy of that implementation.
pub(crate) fn sample_token(logits: &[f32], temperature: f32) -> Result<u32, String> {
    crate::ops::sampling::sample_greedy_or_temperature(logits, temperature)
}

pub fn static_q8_matrix(
    source: &dyn TensorSource,
    name: &str,
    columns: usize,
    rows: usize,
) -> Result<&'static [u8], String> {
    static_q8_tensor(
        source,
        name,
        &[
            usize_to_u64(columns, "matrix columns")?,
            usize_to_u64(rows, "matrix rows")?,
        ],
    )
}

pub fn static_q8_tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
) -> Result<&'static [u8], String> {
    let bytes = checked_tensor(source, name, dims, GGMLType::Q8_0)?;
    Ok(unsafe { std::mem::transmute::<&[u8], &'static [u8]>(bytes) })
}

pub fn static_tensor(
    source: &dyn TensorSource,
    name: &str,
    dims: &[u64],
    ggml_type: GGMLType,
) -> Result<&'static [u8], String> {
    let bytes = checked_tensor(source, name, dims, ggml_type)?;
    Ok(unsafe { std::mem::transmute::<&[u8], &'static [u8]>(bytes) })
}

/// Borrow a tensor's bytes after checking its shape, type and payload.
///
/// The check itself lives in [`crate::core::tensor::typed_tensor_bytes`];
/// this stays as the qwen3 entry point. The payload is measured by the
/// shared check, which follows the type's block layout rather than the
/// element count.
pub fn checked_tensor<'a>(
    source: &'a dyn TensorSource,
    name: &str,
    dims: &[u64],
    ggml_type: GGMLType,
) -> Result<&'a [u8], String> {
    crate::core::tensor::typed_tensor_bytes(source, name, dims, ggml_type)
}

pub fn checked_product(name: &str, left: usize, right: usize) -> Result<usize, String> {
    left.checked_mul(right)
        .ok_or_else(|| format!("{name} overflows usize"))
}

pub fn check_allocation(name: &str, len: usize, element_bytes: usize) -> Result<(), String> {
    let bytes = checked_product(name, len, element_bytes)?;
    if bytes > isize::MAX as usize {
        return Err(format!("{name} allocation is too large"));
    }
    Ok(())
}

pub fn usize_to_u64(value: usize, name: &str) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{name} does not fit u64"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::qwen3::trunk::config::{Qwen3Config, Qwen3Rope};
    use crate::models::qwen3::trunk::tests::{
        qwen2vl_metadata_source, qwen3vl_4b_metadata_source, qwen3vl_metadata_source,
    };

    /// `qwen2vl` must resolve to M-RoPE, not to Interleaved.
    ///
    /// Both `qwen2vl` and `qwen3vl` carry `*.rope.dimension_sections`, so a
    /// single arm would hand the Qwen2.5-VL text tower the Qwen3-VL flavor and
    /// silently change every qwen2vl model's positional encoding. The two
    /// families use different multimodal rope layouts, so the arch has to be
    /// part of the decision.
    #[test]
    fn qwen2vl_uses_mrope_and_keeps_qkv_bias() {
        let config = Qwen3Config::from_source(&qwen2vl_metadata_source()).unwrap();
        assert_eq!(
            config.rope,
            Qwen3Rope::Mrope {
                sections: [16, 24, 24, 0]
            }
        );
        // qwen2vl is the only arch carrying QKV bias, and it must not pick up
        // QK norm; both would be wrong for this checkpoint.
        assert!(config.has_qkv_bias);
        assert!(!config.has_qk_norm);
        assert_eq!(config.architecture, "qwen2vl");
    }

    /// The padded fourth section must not become a fourth rotary segment.
    ///
    /// `sections` arrives as `[16, 24, 24, 0]`; `rope_mrope` sums to 64 and
    /// indexes `i % 64` over `half = 64` lanes, so the `axis 3` arm is
    /// unreachable. This pins the numbers that make that true.
    #[test]
    fn qwen2vl_mrope_sections_sum_to_one_head_half() {
        let sections = [16, 24, 24, 0];
        let total: i32 = sections.iter().sum();
        let head_dim = 128usize;
        assert_eq!(total as usize, head_dim / 2);
        assert_eq!(sections[3], 0);
        // Every lane lands in axis 0/1/2, so the trailing zero is inert.
        for i in 0..head_dim / 2 {
            let sector = i % total as usize;
            assert!(sector < 64, "lane {i} would reach the fourth axis");
        }
    }

    /// Splitting `qwen2vl` onto Mrope must not disturb the Qwen3-VL arms.
    #[test]
    fn qwen3vl_and_qwen3_stay_on_neox_or_interleaved() {
        let qwen3vl = Qwen3Config::from_source(&qwen3vl_metadata_source()).unwrap();
        assert_eq!(
            qwen3vl.rope,
            Qwen3Rope::Interleaved {
                sections: [24, 20, 20, 0],
                n_dims: 128,
            }
        );
        let qwen3vl_4b = Qwen3Config::from_source(&qwen3vl_4b_metadata_source()).unwrap();
        assert!(matches!(qwen3vl_4b.rope, Qwen3Rope::Interleaved { .. }));
    }

    #[test]
    fn qwen3vl_requires_qk_norm_and_fixed_imrope_sections() {
        let config = Qwen3Config::from_source(&qwen3vl_metadata_source()).unwrap();
        assert!(config.has_qk_norm);
        assert_eq!(
            config.rope,
            Qwen3Rope::Interleaved {
                sections: [24, 20, 20, 0],
                n_dims: 128,
            }
        );
        assert_eq!(config.n_deepstack_layers, 3);
    }

    /// `Qwen3-VL-4B-Instruct` (Qwen3-4B LLM backbone) had no allowlist
    /// entry before 2026-10-01 and was rejected at config load with
    /// "Unsupported main-model configuration" because `n_embd=2560`,
    /// `n_layer=36`, `n_head=32`, `n_ff=9728` did not match either the
    /// 1024-dim 28-layer or the 2048-dim 28-layer existing entries.
    /// Real weight: `Qwen/Qwen3-VL-4B-Instruct-GGUF` Q4_K_M
    /// (`Qwen3VL-4B-Instruct-Q4_K_M.gguf`).
    #[test]
    fn qwen3vl_4b_loads_through_qwen3_allowed_dimensions_whitelist() {
        let config = Qwen3Config::from_source(&qwen3vl_4b_metadata_source())
            .expect("Qwen3-VL-4B must pass the Qwen3AllowedDimensions whitelist");
        assert_eq!(config.n_embd, 2560);
        assert_eq!(config.n_layer, 36);
        assert_eq!(config.n_head, 32);
        assert_eq!(config.n_head_kv, 8);
        assert_eq!(config.n_ff, 9728);
        assert_eq!(config.n_ctx, 262_144);
        assert!(
            (config.freq_base - 5_000_000.0).abs() < 1.0,
            "freq_base={}",
            config.freq_base
        );
        assert_eq!(
            config.rope,
            Qwen3Rope::Interleaved {
                sections: [24, 20, 20, 0],
                n_dims: 128,
            }
        );
    }

    #[test]
    fn session_capacity_is_prompt_plus_generation_not_model_context() {
        assert_eq!(checked_session_capacity(23, 17, 65_536).unwrap(), 40);
        assert!(checked_session_capacity(65_500, 37, 65_536).is_err());
        assert!(checked_session_capacity(usize::MAX, 1, 65_536).is_err());
    }

    #[test]
    fn decoder_does_not_evaluate_the_last_generated_token() {
        assert_eq!(checked_decoder_steps(23, 17, 65_536).unwrap(), 39);
    }

    #[test]
    fn generated_positions_continue_from_prompt_text_positions() {
        let prompt = [[7, 8, 9, 10], [42, 100, 200, 300]];
        assert_eq!(
            checked_generated_position(&prompt, 0).unwrap(),
            [43, 43, 43, 0]
        );
        assert_eq!(
            checked_generated_position(&prompt, 1).unwrap(),
            [44, 44, 44, 0]
        );
        assert!(checked_generated_position(&[[usize::MAX; 4]], 0).is_err());
    }

    #[test]
    fn decoder_input_rejects_position_and_embedding_shape_mismatch() {
        assert!(validate_input_shapes(3, 1024, 2, None).is_err());
        assert!(validate_input_shapes(3, 1024, 3, Some(3 * 1024 - 1)).is_err());
    }

    #[test]
    fn greedy_ties_choose_the_lowest_token_id() {
        assert_eq!(greedy_token(&[1.0, 2.0, 2.0]).unwrap(), 1);
        assert!(greedy_token(&[1.0, f32::NAN]).is_err());
    }
}

/// The decode step's host-side split, in nanoseconds.
///
/// The device's own clock cannot see this: the host reads the logits and
/// the KV delta back, and those copies happen between the device's
/// submissions. Three segments:
///
/// 0. the device forward pass (record + submit + wait),
/// 1. the KV delta commit to the host's shadow cache,
/// 2. the logits copy and the commit of the token.
///
/// Inert unless `RMI_QWEN3_DECODE_PROFILE` is set.
#[derive(Clone, Copy, Default)]
pub(crate) struct DecodeProfile {
    enabled: bool,
    nanos: [u64; 7],
    steps: u64,
}

impl DecodeProfile {
    pub(crate) fn add(&mut self, segment: usize, nanos: u64) {
        if self.enabled {
            self.nanos[segment] += nanos;
            self.steps += 1;
        }
    }
}

/// The process-wide decode profile.
static DECODE_PROFILE: std::sync::Mutex<Option<DecodeProfile>> = std::sync::Mutex::new(None);

/// Whether the decode profile is collected.
///
/// Read once: the hot path is a decode step, and `std::env::var_os`
/// allocates on every call.
fn decode_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RMI_QWEN3_DECODE_PROFILE").is_some())
}

/// Add one segment of one decode step to the global profile.
pub(crate) fn add_decode_segment(segment: usize, nanos: u64) {
    if !decode_profile_enabled() {
        return;
    }
    let mut guard = DECODE_PROFILE.lock().expect("decode profile poisoned");
    let profile = guard.get_or_insert(DecodeProfile {
        enabled: true,
        ..DecodeProfile::default()
    });
    profile.nanos[segment] += nanos;
    profile.steps += 1;
}

/// Print the decode step's host-side split.
pub(crate) fn dump_decode_profile() {
    let mut guard = DECODE_PROFILE.lock().expect("decode profile poisoned");
    let Some(profile) = guard.take() else {
        return;
    };
    if !profile.enabled || profile.steps == 0 {
        return;
    }
    let ms = |nanos: u64| nanos as f64 / 1.0e6;
    eprintln!(
        "[GPU-DECODE-PROFILE] {} segments: forward {:.1}ms  kv {:.1}ms  logits {:.1}ms          prefill-total {:.1}ms  sample {:.1}ms  push {:.1}ms  step-total {:.1}ms",
        profile.steps,
        ms(profile.nanos[0]),
        ms(profile.nanos[1]),
        ms(profile.nanos[2]),
        ms(profile.nanos[3]),
        ms(profile.nanos[4]),
        ms(profile.nanos[5]),
        ms(profile.nanos[6]),
    );
}
