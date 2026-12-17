//! Neox-style RoPE: rotate lo/hi halves independently.
//!
//! Public API (vanilla first, scaling last):
//! - [`rope_neox_inplace`] — vanilla RoPE-Neox. The default for
//!   every llama-family arch without linear position scaling
//!   (llama / mistral / qwen / qwen3 / phi-2 / phi-3 / phi-4 /
//!    gemma2 / gemma3 270M / gemma3 1B / bitnet b1.58 / etc.).
//!   Builds the sin/cos table once per token and dispatches to
//!   the AVX2 / NEON / scalar apply kernel. No `pos * factor`
//!   multiply — callers that don't need linear scaling should
//!   use this entry point instead of passing `factor = 1.0`
//!   to [`rope_neox_inplace_with_factor`].
//! - [`rope_neox_inplace_with_factor`] — same but with linear
//!   position scaling (`theta_i = pos * factor * freq_base^(-2i/d)`).
//!   Only gemma3 4B+ / 12B / 27B needs this — they declare
//!   `gemma3.rope.scaling.factor = 8.0` to extend context 32k
//!   → 256k. Every other arch passes `1.0` to this entry
//!   point, but those callers should migrate to
//!   [`rope_neox_inplace`] to avoid the wasted multiply.
//!
//! Shared private:
//! - [`build_cos_sin_table_and_apply`] — builds the cos/sin
//!   table starting from a caller-supplied `theta_0`, then
//!   dispatches to the AVX2 / NEON / scalar kernel. The two
//!   public entry points funnel through this helper so the
//!   per-arch kernels (`rope_neox_inplace_avx2` / `_neon` /
//!   `_scalar`) live in exactly one place.
//! - [`rope_neox_inplace_avx2`] / [`rope_neox_inplace_neon`] /
//!   [`rope_neox_inplace_scalar`] — the actual rotation loop.
//!   Naming follows the `[name]-[inplace]-[arch]` convention
//!   from `math/exp.rs`.

#[inline]
pub fn rope_sin_cos(theta: f32) -> (f32, f32) {
    let (sin, cos) = super::mrope::sin_cos(theta);
    (cos, sin)
}

/// Vanilla RoPE-Neox with no position scaling.
///
/// `theta_i = pos * freq_base^(-2i/d)`. Use this for plain
/// llama / mistral / qwen / qwen3 / phi-2 / phi-3 / phi-4 /
/// gemma2 / gemma3 270M / gemma3 1B / bitnet b1.58 — every arch
/// that doesn't declare `rope.scaling.factor > 1.0`.
///
/// Equivalent to [`rope_neox_inplace_with_factor`] with
/// `factor = 1.0` but skips the `pos * factor` multiply (saves
/// one fmul per call; the rotation loop is the same).
pub fn rope_neox_inplace(x: &mut [f32], pos: usize, head_dim: usize, freq_base: f32) {
    // `theta_0 = pos as f32` — no factor multiply.
    build_cos_sin_table_and_apply(x, pos as f32, head_dim, freq_base, false, None);
}

/// Separate libm calls and F32 rotation products for quantization-sensitive loops.
pub fn rope_neox_inplace_precise(x: &mut [f32], pos: usize, head_dim: usize, freq_base: f32) {
    build_cos_sin_table_and_apply(x, pos as f32, head_dim, freq_base, true, None);
}

/// GGUF per-pair frequency divisors, as consumed by ggml_rope_ext.
///
/// The GGUF `rope_freqs.weight` tensor holds one **divisor** per head-dim
/// pair, and ggml applies them as multipliers on the angle:
///
/// ```text
/// angle_i = pos * freq_base^(-2i/d) / divisors[i]
/// ```
///
/// llama.cpp stores the tensor's values as divisors and converts them to
/// multipliers (`1.0f / freq`) when it builds the graph, so dividing here is
/// the same quantity. The same formula appears in
/// `src/models/gemma4/trunk/forward.rs::apply_rope_ggml`, which is where the
/// GGUF convention was first pinned in this repository.
///
/// A divisor of `1.0` leaves the pair on the ordinary RoPE angle. A very
/// large divisor (`1e30` in LFM3-1.7B's `rope_freqs.weight`) drives the
/// angle to zero, which freezes the pair: `cos(0) = 1` and `sin(0) = 0` leave
/// the two channels untouched. That is how LFM3 gives half of its head
/// dimensions no rotary component at all.
///
/// `divisors` must cover every pair, so its length is `head_dim / 2`; the
/// model layer checks that when it loads the tensor. A shorter slice is a
/// caller bug: the debug build reports it, and a release build treats the
/// missing pairs as unscaled instead of panicking.
pub fn rope_neox_inplace_with_freqs(
    x: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    divisors: &[f32],
) {
    debug_assert_eq!(
        divisors.len(),
        head_dim / 2,
        "rope frequency divisors must cover every head-dim pair"
    );
    build_cos_sin_table_and_apply(x, pos as f32, head_dim, freq_base, false, Some(divisors));
}

/// [`rope_neox_inplace_with_freqs`] with separate libm calls for the
/// sine and cosine.
///
/// The fused `sin_cos` the default path uses rounds differently from two
/// independent libm calls, and llama.cpp's reference takes the second form.
/// Use this variant when the rotation has to line up with that reference
/// bit for bit; the plain variant is the cheaper default.
pub fn rope_neox_inplace_with_freqs_precise(
    x: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    divisors: &[f32],
) {
    debug_assert_eq!(
        divisors.len(),
        head_dim / 2,
        "rope frequency divisors must cover every head-dim pair"
    );
    build_cos_sin_table_and_apply(x, pos as f32, head_dim, freq_base, true, Some(divisors));
}

/// RoPE-Neox with linear position scaling.
///
/// `theta_i = pos * factor * freq_base^(-2i/d)`. Currently the
/// only arch that uses `factor > 1.0` is gemma3 4B+/12B/27B
/// (`gemma3.rope.scaling.factor = 8.0` to extend context 32k
/// → 256k); the gemma3 trunk reads `cfg.rope_factor` from
/// metadata and passes it here. Same form as GPT-NeoX /
/// PaLM-style RoPE extension. Callers that pass `factor = 1.0`
/// should migrate to [`rope_neox_inplace`] to avoid the
/// extra multiply.
pub fn rope_neox_inplace_with_factor(
    x: &mut [f32],
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    factor: f32,
) {
    // `theta_0 = pos as f32 * factor` — this is the only place
    // the public entry points diverge.
    build_cos_sin_table_and_apply(x, pos as f32 * factor, head_dim, freq_base, false, None);
}

/// Build the cos/sin table once per token and dispatch to the
/// SIMD / scalar rotation kernel. The two public entry points
/// differ only in their `theta_0`; everything below is shared.
///
/// Table-build cost: `O(head_dim / 2)` `powf` + `sin_cos` calls
/// (identical across heads at the same `pos`, so we cache once
/// and broadcast). Apply cost: `O(x.len())` f32 muls + adds
/// under the per-arch kernel below.
#[inline]
fn build_cos_sin_table_and_apply(
    x: &mut [f32],
    theta_0: f32,
    head_dim: usize,
    freq_base: f32,
    precise: bool,
    divisors: Option<&[f32]>,
) {
    let half = head_dim / 2;
    let n_heads = x.len() / head_dim;
    if half == 0 || n_heads == 0 {
        return;
    }
    let mut cos_table = vec![0.0f32; half];
    let mut sin_table = vec![0.0f32; half];
    let theta_scale = freq_base.powf(-2.0 / head_dim as f32);
    let mut theta = theta_0;
    for i in 0..half {
        // A short divisor list is a caller bug that the debug build reports;
        // a release build treats the missing pairs as unscaled rather than
        // panicking inside the loop.
        let angle = match divisors {
            Some(divisors) => theta / divisors.get(i).copied().unwrap_or(1.0),
            None => theta,
        };
        let (c, s) = if precise {
            let (sin, cos) = super::mrope::sin_cos_precise(angle);
            (cos, sin)
        } else {
            rope_sin_cos(angle)
        };
        cos_table[i] = c;
        sin_table[i] = s;
        theta *= theta_scale;
    }
    if precise {
        rope_neox_inplace_scalar(x, n_heads, head_dim, &cos_table, &sin_table);
        return;
    }
    rope_neox_apply_coefficients(x, head_dim, &cos_table, &sin_table);
}

/// Apply an F32 cosine/sine table using the existing SIMD rotation kernels.
pub(crate) fn rope_neox_apply_coefficients(
    x: &mut [f32],
    head_dim: usize,
    cos_table: &[f32],
    sin_table: &[f32],
) {
    assert_eq!(cos_table.len(), head_dim / 2);
    assert_eq!(sin_table.len(), head_dim / 2);
    let n_heads = x.len() / head_dim;
    #[cfg(target_arch = "x86_64")]
    {
        if super::super::has_avx2_fma() {
            unsafe { rope_neox_inplace_avx2(x, n_heads, head_dim, cos_table, sin_table) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if super::super::has_neon() {
            unsafe { rope_neox_inplace_neon(x, n_heads, head_dim, cos_table, sin_table) };
            return;
        }
    }
    rope_neox_inplace_scalar(x, n_heads, head_dim, cos_table, sin_table);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rope_neox_inplace_avx2(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    use std::arch::x86_64::*;
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let lo_ptr = x.as_mut_ptr().add(base);
        let hi_ptr = x.as_mut_ptr().add(base + half);
        let mut i = 0;
        while i + 8 <= half {
            let cos_v = _mm256_loadu_ps(cos.as_ptr().add(i));
            let sin_v = _mm256_loadu_ps(sin.as_ptr().add(i));
            let x_lo = _mm256_loadu_ps(lo_ptr.add(i));
            let x_hi = _mm256_loadu_ps(hi_ptr.add(i));
            // Match the scalar op order `x0 * cos_a + (-x1) * sin_a`
            // (negation is exact, then mul, then add) so the intermediate
            // values round identically and the result is bit-exact with
            // the pinned ggml reference. FMA would fuse the mul+add and
            // produce 1-ULP differences on some inputs.
            let neg_x_hi = _mm256_sub_ps(_mm256_setzero_ps(), x_hi);
            let prod_lo = _mm256_mul_ps(x_lo, cos_v);
            let prod_hi = _mm256_mul_ps(neg_x_hi, sin_v);
            let new_lo = _mm256_add_ps(prod_lo, prod_hi);
            let prod_hi2 = _mm256_mul_ps(x_hi, cos_v);
            let prod_lo2 = _mm256_mul_ps(x_lo, sin_v);
            let new_hi = _mm256_add_ps(prod_lo2, prod_hi2);
            _mm256_storeu_ps(lo_ptr.add(i), new_lo);
            _mm256_storeu_ps(hi_ptr.add(i), new_hi);
            i += 8;
        }
        while i < half {
            let x0 = *lo_ptr.add(i);
            let x1 = *hi_ptr.add(i);
            *lo_ptr.add(i) = x0 * cos[i] + (-x1) * sin[i];
            *hi_ptr.add(i) = x0 * sin[i] + x1 * cos[i];
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rope_neox_inplace_neon(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    use std::arch::aarch64::*;
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let lo_ptr = x.as_mut_ptr().add(base);
        let hi_ptr = x.as_mut_ptr().add(base + half);
        let mut i = 0;
        while i + 4 <= half {
            let cos_v = vld1q_f32(cos.as_ptr().add(i));
            let sin_v = vld1q_f32(sin.as_ptr().add(i));
            let x_lo = vld1q_f32(lo_ptr.add(i));
            let x_hi = vld1q_f32(hi_ptr.add(i));
            let neg_hi_sin = vmulq_f32(vnegq_f32(x_hi), sin_v);
            let new_lo = vfmaq_f32(neg_hi_sin, x_lo, cos_v);
            let hi_cos = vmulq_f32(x_hi, cos_v);
            let new_hi = vfmaq_f32(hi_cos, x_lo, sin_v);
            vst1q_f32(lo_ptr.add(i), new_lo);
            vst1q_f32(hi_ptr.add(i), new_hi);
            i += 4;
        }
        while i < half {
            let x0 = *lo_ptr.add(i);
            let x1 = *hi_ptr.add(i);
            *lo_ptr.add(i) = x0.mul_add(cos[i], -(x1 * sin[i]));
            *hi_ptr.add(i) = x0.mul_add(sin[i], x1 * cos[i]);
            i += 1;
        }
    }
}

pub(crate) fn rope_neox_inplace_scalar(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = x[base + i];
            let x1 = x[base + i + half];
            x[base + i] = x0 * cos[i] - x1 * sin[i];
            x[base + i + half] = x0 * sin[i] + x1 * cos[i];
        }
    }
}

/// Rope with a caller-supplied cos/sin table and bf16-quantised
/// intermediates.
///
/// Unlike [`rope_neox_inplace_with_factor`] this entry point does not compute the
/// sin/cos table internally — the caller is expected to pre-quantise
/// cos/sin to BF16 (matching the upstream `bf(angle.cos())` /
/// `bf(angle.sin())` round-trips) and to handle any rope variant
/// (`linear_factor`, llama3 wavelength smoothing, etc.).
///
/// The mul/add output is round-tripped through BF16 to mirror the
/// upstream `bf(bf(a*c) + bf(-b*s))` / `bf(bf(b*c) + bf(a*s))`
/// rotation contract.  This is what the Breeze transformer needs to
/// keep its per-element bf-round trip semantics bit-exact while
/// running the per-head rotation through SIMD.
///
/// This is the wrapper the Breeze, Vela3 and Yue2 dispatchers call: one
/// `rope_neox_inplace_with_table(...)` replaces their hand-written scalar
/// rope, and the per-element bf-round trip stays bit-exact.
#[allow(dead_code)]
pub fn rope_neox_inplace_with_table(x: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    debug_assert_eq!(cos.len(), sin.len());
    debug_assert!(head_dim % 2 == 0);
    let half = head_dim / 2;
    let n_heads = x.len() / head_dim;
    if half == 0 || n_heads == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if super::super::has_avx2_fma() {
            unsafe { rope_neox_inplace_with_table_avx2(x, n_heads, head_dim, cos, sin) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if super::super::has_neon() {
            unsafe { rope_neox_inplace_with_table_neon(x, n_heads, head_dim, cos, sin) };
            return;
        }
    }
    rope_neox_inplace_with_table_scalar(x, n_heads, head_dim, cos, sin);
}

fn rope_neox_inplace_with_table_scalar(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x0 = x[base + i];
            let x1 = x[base + i + half];
            x[base + i] = bf16_round(bf16_round(x0 * cos[i]) + bf16_round(-x1 * sin[i]));
            x[base + i + half] = bf16_round(bf16_round(x1 * cos[i]) + bf16_round(x0 * sin[i]));
        }
    }
}

#[inline(always)]
fn bf16_round(v: f32) -> f32 {
    let bits = v.to_bits();
    let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
    let rounded = bits.wrapping_add(rounding) >> 16;
    f32::from_bits(rounded << 16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn rope_neox_inplace_with_table_avx2(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    use std::arch::x86_64::*;
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let lo_ptr = x.as_mut_ptr().add(base);
        let hi_ptr = x.as_mut_ptr().add(base + half);
        let mut i = 0;
        while i + 8 <= half {
            let cos_v = _mm256_loadu_ps(cos.as_ptr().add(i));
            let sin_v = _mm256_loadu_ps(sin.as_ptr().add(i));
            let x_lo = _mm256_loadu_ps(lo_ptr.add(i));
            let x_hi = _mm256_loadu_ps(hi_ptr.add(i));
            // Mirror the scalar op order exactly so the bf-round
            // contract lines up: bf_round(a * c), bf_round(-b * s),
            // bf_round(sum).  The intermediate bf-round steps match
            // the upstream BF16-quantised rope simulation; skipping
            // them collapses three rounding decisions into one and
            // causes 1-bf16-ULP drift.
            let neg_x_hi = _mm256_sub_ps(_mm256_setzero_ps(), x_hi);
            let ac = bf16_round_ps(_mm256_mul_ps(x_lo, cos_v));
            let neg_bs = bf16_round_ps(_mm256_mul_ps(neg_x_hi, sin_v));
            let new_lo = bf16_round_ps(_mm256_add_ps(ac, neg_bs));
            let bc = bf16_round_ps(_mm256_mul_ps(x_hi, cos_v));
            let as_ = bf16_round_ps(_mm256_mul_ps(x_lo, sin_v));
            let new_hi = bf16_round_ps(_mm256_add_ps(bc, as_));
            _mm256_storeu_ps(lo_ptr.add(i), new_lo);
            _mm256_storeu_ps(hi_ptr.add(i), new_hi);
            i += 8;
        }
        while i < half {
            let x0 = *lo_ptr.add(i);
            let x1 = *hi_ptr.add(i);
            *lo_ptr.add(i) = bf16_round(bf16_round(x0 * cos[i]) + bf16_round(-x1 * sin[i]));
            *hi_ptr.add(i) = bf16_round(bf16_round(x1 * cos[i]) + bf16_round(x0 * sin[i]));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bf16_round_ps(a: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), a);
    for lane in &mut buf {
        let bits = lane.to_bits();
        let rounding = 0x7fff_u32 + ((bits >> 16) & 1);
        let rounded = bits.wrapping_add(rounding) >> 16;
        *lane = f32::from_bits(rounded << 16);
    }
    _mm256_loadu_ps(buf.as_ptr())
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn rope_neox_inplace_with_table_neon(
    x: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    use std::arch::aarch64::*;
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        let lo_ptr = x.as_mut_ptr().add(base);
        let hi_ptr = x.as_mut_ptr().add(base + half);
        let mut i = 0;
        while i + 4 <= half {
            let cos_v = vld1q_f32(cos.as_ptr().add(i));
            let sin_v = vld1q_f32(sin.as_ptr().add(i));
            let x_lo = vld1q_f32(lo_ptr.add(i));
            let x_hi = vld1q_f32(hi_ptr.add(i));
            // Mirror the scalar op order exactly so the bf-round
            // contract lines up: bf_round(a * c), bf_round(-b * s),
            // bf_round(sum).  The intermediate bf-round steps match
            // the upstream BF16-quantised rope simulation; skipping
            // them collapses three rounding decisions into one and
            // causes 1-bf16-ULP drift.
            let neg_x_hi = vnegq_f32(x_hi);
            let ac = bf16_roundq_f32(vmulq_f32(x_lo, cos_v));
            let neg_bs = bf16_roundq_f32(vmulq_f32(neg_x_hi, sin_v));
            let new_lo = bf16_roundq_f32(vaddq_f32(ac, neg_bs));
            let bc = bf16_roundq_f32(vmulq_f32(x_hi, cos_v));
            let as_ = bf16_roundq_f32(vmulq_f32(x_lo, sin_v));
            let new_hi = bf16_roundq_f32(vaddq_f32(bc, as_));
            vst1q_f32(lo_ptr.add(i), new_lo);
            vst1q_f32(hi_ptr.add(i), new_hi);
            i += 4;
        }
        while i < half {
            let x0 = *lo_ptr.add(i);
            let x1 = *hi_ptr.add(i);
            *lo_ptr.add(i) = bf16_round(bf16_round(x0 * cos[i]) + bf16_round(-x1 * sin[i]));
            *hi_ptr.add(i) = bf16_round(bf16_round(x1 * cos[i]) + bf16_round(x0 * sin[i]));
            i += 1;
        }
    }
}

/// Round every f32 lane to bf16 (round-to-nearest-even) and back to f32,
/// entirely in integer vector lanes -- aarch64 has no f32->bf16 conversion
/// instruction without the bf16 extension, but the rounding is a pure
/// bit operation: add `0x7fff + lsb` and take the upper half.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn bf16_roundq_f32(a: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let bits = vreinterpretq_u32_f32(a);
    // rounding = 0x7fff + ((bits >> 16) & 1)
    let lsb = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1));
    let rounding = vaddq_u32(vdupq_n_u32(0x7fff), lsb);
    // rounded = (bits + rounding) >> 16, then back into the f32 exponent
    // field: << 16.  The two shifts cancel arithmetically except for the
    // bits the add carries into them, which is exactly the rounding.
    let rounded = vshrq_n_u32(vaddq_u32(bits, rounding), 16);
    vreinterpretq_f32_u32(vshlq_n_u32(rounded, 16))
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    /// The expected values are llama.cpp's ARM output, recorded on real
    /// aarch64 hardware. The table is computed by the **libm** (`sincosf`,
    /// through LLVM's fused `sin_cos`), and the last bit of a
    /// transcendental belongs to the libm that computed it: the same
    /// expression on x86 gives exactly the recorded bits, while the
    /// emulator's glibc gives a neighbour. So the table is compared within
    /// one ULP, and the rotation -- which mixes two table values, so it
    /// inherits that ULP twice -- within four.
    ///
    /// The bit-exact claim is not lost: the x86 side of this repository
    /// pins the same kind of values through the SLEEF path, which is a
    /// pure-Rust port and therefore architecture-independent
    /// (`src/ops/rope/tests.rs`).
    fn within_ulp(actual: f32, expected_bits: u32, ulps: i32) -> bool {
        let difference = (actual.to_bits() as i32) - (expected_bits as i32);
        difference.abs() <= ulps
    }

    #[test]
    fn rope_neox_matches_llama_arm_raw_bits() {
        let theta_scale = 10_000.0f32.powf(-2.0 / 256.0);
        let theta = (0..10).fold(1.0f32, |theta, _| theta * theta_scale);
        let (cos, sin) = rope_sin_cos(theta);
        assert!(
            within_ulp(cos, 0x3f62_3dd5, 1),
            "cos = {:#x}, expected {:#x}",
            cos.to_bits(),
            0x3f62_3dd5
        );
        assert!(
            within_ulp(sin, 0x3eef_96e2, 1),
            "sin = {:#x}, expected {:#x}",
            sin.to_bits(),
            0x3eef_96e2
        );

        let mut values = vec![0.0f32; 256];
        values[2] = f32::from_bits(0x3ec4_d666);
        values[10] = f32::from_bits(0x3e82_5ca5);
        values[130] = f32::from_bits(0xbccb_b52e);
        values[138] = f32::from_bits(0xbd7e_afee);

        rope_neox_inplace(&mut values, 1, 256, 10_000.0);

        for (index, expected) in [
            (2usize, 0x3e89_3aeeu32),
            (10, 0x3e82_1b0c),
            (130, 0x3e8d_afa8),
            (138, 0x3d83_783d),
        ] {
            assert!(
                within_ulp(values[index], expected, 4),
                "values[{index}] = {:#x}, expected {:#x}",
                values[index].to_bits(),
                expected
            );
        }
    }

    /// The with_table family is a different numeric contract from
    /// [`rope_neox_inplace`]: every product and every sum passes a bf16
    /// round-trip. This pins the NEON kernel against the scalar
    /// reference of that contract -- bit-exact, because the rounds and
    /// the multiply/add order are mirrored lane for lane, and no
    /// transcendental is involved (the table is caller-supplied).
    ///
    /// The input pattern walks the rounding edge cases: values whose
    /// bf16 rounding is a tie, products that carry into the exponent,
    /// and negative lanes on both halves.
    #[test]
    fn rope_neox_with_table_neon_matches_scalar_bits() {
        if !crate::ops::has_neon() {
            return;
        }
        let half = 64usize;
        let head_dim = half * 2;
        let n_heads = 3usize;
        let cos: Vec<f32> = (0..half)
            .map(|i| ((i as f32 * 0.137).cos() * 0.5 + 0.25))
            .collect();
        let sin: Vec<f32> = (0..half).map(|i| (i as f32 * 0.137).sin()).collect();
        let make = |seed: f32| -> Vec<f32> {
            (0..n_heads * head_dim)
                .map(|i| {
                    let t = i as f32 * 0.011;
                    ((t.sin() * 1.5 + seed) * (t.cos() * 2.0)) as f32
                })
                .collect::<Vec<_>>()
                .into_iter()
                .zip(0..n_heads * head_dim)
                .map(|(v, i)| if i % 7 == 0 { -v } else { v })
                .collect()
        };
        let mut scalar = make(0.3);
        let mut neon = make(0.3);
        rope_neox_inplace_with_table_scalar(&mut scalar, n_heads, head_dim, &cos, &sin);
        rope_neox_inplace_with_table(&mut neon, head_dim, &cos, &sin);
        for (index, (a, b)) in scalar.iter().zip(neon.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "lane {index}: neon {} vs scalar {}",
                b,
                a
            );
        }
    }
}
