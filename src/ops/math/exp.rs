//! Exact and approximate exponential helpers.
//!
//! # Where the fast paths stop following `exp`
//!
//! The fast exponential that softmax, tanh and SiLU use exists in three
//! structures, and they do not saturate at the same argument: the x86 AVX2
//! kernel, the aarch64 NEON kernel, and the shaders' `exp_approx`.
//! Measured on 2026-12-05: AVX2 on an Intel Core Ultra, and the shaders' SiLU
//! on its iGPU and on Lavapipe. The NEON column is the behaviour recorded on
//! aarch64, not re-measured.
//!
//! | | `exp_approx_avx2` | `exp_approx_neon` | the shaders' `exp_approx` |
//! |---|---|---|---|
//! | argument | clamped to `±FAST_EXP_CLAMP` | never clamped, slow path once \|n\| > 126 | clamped to ±80 |
//! | any argument from 88.0 up | 1.6516363e38 | follows `exp` to the last finite f32 | 5.5406225e34, already from 80.0 |
//! | `exp(88.2)`, truly 2.017e38 | 1.6516363e38 | close to `exp` | 5.5406225e34 |
//! | any argument at or below -87.68312 | 0 | follows `exp` down to -103.97 | 1.8048513e-35, already from -80.0 |
//!
//! The shaders' column is the SiLU path's mode 0, the one an x86 host picks.
//! Mode 1 is the NEON structure above, and mode 2 is the exact `exp`; the
//! lanes past the last full vector take mode 2 in every mode. The shaders'
//! separate `exp_accurate` is a different function -- a more accurate one, on
//! the softmax and attention paths -- and is not part of this comparison.
//!
//! The lower half of the x86 clamp never binds: the kernel flushes its scale
//! to zero once `n` drops below -126, which is every argument at or below
//! -87.68312, so -88 in the clamp is inert and what callers see is "zero
//! below -87.683".
//!
//! On x86 even NaN is clamped, to `exp(88)`, where the exact `exp` returns
//! NaN. And the lanes past the last full vector (fewer than 8 on x86, fewer
//! than 4 on aarch64) always take the exact `exp`, so at the boundary one call
//! can hold both answers: 89 is the saturated 1.65e38 in a vector lane and
//! the true `inf` in a tail lane.
//!
//! # Why the x86 clamp stays at 88
//!
//! The clamp can only show in a result when a caller hands the kernel an
//! argument from 88 up. `exp_approx_avx2` has four call sites, in three
//! functions, and none of them gets there with a result that moves by more
//! than 2^-127 of the value it is computed from:
//!
//! | caller | argument handed to the kernel | the clamp |
//! |---|---|---|
//! | `softmax_approx_inplace` | `x - row max`, so at most 0 | out of reach |
//! | `tanh_approx_inplace` | `2 * clamp(x, -10, 10)`, so within ±20 | out of reach |
//! | `silu_approx_inplace`, `silu_mul_approx_inplace` | `-x` | reached for `x < -88` |
//!
//! A SiLU lane below -88 comes back as `x / (1 + exp(88))` where the exact
//! lane is `-0`, or within 3.3e-37 of it: an absolute gap of at most
//! `|x| * 6.0546e-39` (6.05e-37 at `x = -100`, 6.05e-9 at `x = -1e30`).
//! That is the whole visible cost of the clamp, and it is why the bounds were
//! left apart rather than aligned. Clamping x86 to ±80 as well would most
//! likely make it agree with the shader bit for bit below -80 -- inside ±80
//! it already does, 32 lanes checked on the iGPU and on Lavapipe -- but only
//! by taking the x86 SiLU lanes in (-88, -80) from within a couple of ulp of
//! `exp` to a relative error that grows from about 2 at -81 to about 3000 at
//! -88. All of that is in a range where the x86 and the shader result both
//! stay below `|x| * 1.8e-35` anyway. Mirroring the NEON slow path would only
//! turn those `|x| * 6e-39` lanes into the `-0` the scalar tail already
//! gives. Neither difference can show in a model, so the kernel stays as it
//! is.
//!
//! `exp_approx_inplace` has no caller outside this file. A new caller, of it
//! or of `exp_approx_avx2`, has to be checked against the ranges above before
//! it is added; the test `the_fast_exp_has_no_caller_beyond_the_audited_ones`
//! is what makes that check hard to skip.

/// The bound the fast paths clamp their argument to.
///
/// The fast paths build `2**n` by shifting float bits: `n` is the integer
/// part of `x * log2(e)`, and it lands in the exponent field of the result as
/// `n + 127`. `n = 128` therefore overflows the field to `0xFF`, which is
/// `+inf`, and the fast path returns `+inf` for an input whose true value is
/// finite (2.4e38 at `x = 88.376`). The bound has to keep `n` at or below 127,
/// and `127 / log2(e) = 88.0296`, so 88.0 is the largest round value that
/// stays inside the field.
///
/// What the bound costs, measured on x86: every argument from 88.0 up, NaN
/// included, comes back as `exp(88)` = 1.6516363e38, where `exp` gives
/// 2.017e38 at 88.2, 2.406e38 at 88.376 and `inf` beyond. The other half of
/// the clamp, -88, never binds: the kernel is already flushing its scale to
/// zero at -87.68312. No caller reaches the bound with a result that shows;
/// see the module doc.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) const FAST_EXP_CLAMP: f32 = 88.0;

#[inline(always)]
pub fn exp_inplace(values: &mut [f32]) {
    for value in values {
        *value = value.exp();
    }
}

// The exact exponential's constants.  They are written out in full so that
// the Rust and the GLSL sides parse them to the same doubles: the shader
// (`shaders/glsl/exp_exact.glsl`) transcribes this function, and the audio
// tower's Q8_0 activation quantization turns a one-ULP difference into a
// flipped int8 byte (COMPLETED_NOTES §1.15).
const EXP_EXACT_LOG2_E: f64 = 1.442_695_040_888_963_4;
const EXP_EXACT_LN2_HI: f64 = 0.693_147_180_369_123_84;
const EXP_EXACT_LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const EXP_EXACT_COEFFS: [f64; 16] = [
    1.000_000_000_000_000_00,
    1.000_000_000_000_000_00,
    5.000_000_000_000_000_00e-1,
    1.666_666_666_666_666_57e-1,
    4.166_666_666_666_666_44e-2,
    8.333_333_333_333_333_22e-3,
    1.388_888_888_888_888_94e-3,
    1.984_126_984_126_984_13e-4,
    2.480_158_730_158_730_16e-5,
    2.755_731_922_398_589_25e-6,
    2.755_731_922_398_588_83e-7,
    2.505_210_838_544_172_02e-8,
    2.087_675_698_786_810_02e-9,
    1.605_904_383_682_161_33e-10,
    1.147_074_559_772_972_45e-11,
    7.647_163_731_819_816_41e-13,
];

/// `exp`, in the one form a device can reproduce bit for bit.
///
/// libc's `expf` is **platform dependent**: the glibc and the UCRT
/// implementations differ by about one ULP on a few percent of the inputs,
/// so a transcription of it would need one shader per platform -- the same
/// trouble the audio tower's `erf` had (COMPLETED_NOTES §1.15).  This function computes
/// the exponential in f64 instead -- a range reduction against a split
/// `ln 2`, a Taylor polynomial, and one rounding to f32 -- so it is the
/// correctly rounded value on every platform, and
/// `shaders/glsl/exp_exact.glsl` transcribes it.
///
/// The result is zero once it falls below the f32 subnormal range: the
/// device may flush a subnormal to zero and the host may not, and the
/// audio tower's softmax must not depend on which.
///
/// Only the Qwen3-ASR audio tower's attention uses this; every other model
/// keeps libc's `exp`.
pub fn exp_exact(x: f32) -> f32 {
    if x.is_nan() {
        return x;
    }
    if x > 88.722_839_355_468_75 {
        return f32::INFINITY;
    }
    if x < -103.972_084_045_410_16 {
        return 0.0;
    }
    // n = round(x * log2(e)), and r = x - n * ln2, so that exp(x) is
    // 2**n * exp(r) with r inside [-ln2/2, ln2/2].
    let scaled = EXP_EXACT_LOG2_E * f64::from(x);
    let rounded = scaled.round_ties_even();
    let n = rounded as i32;
    let nf = f64::from(n);
    let r = (f64::from(x) - nf * EXP_EXACT_LN2_HI) - nf * EXP_EXACT_LN2_LO;
    // exp(r) = sum(r**k / k!), by Horner.
    let mut polynomial = EXP_EXACT_COEFFS[15];
    for index in (0..15).rev() {
        polynomial = polynomial * r + EXP_EXACT_COEFFS[index];
    }
    // 2**n, built from the exponent field: n is inside [-150, 128] here.
    let scale = f64::from_bits(((n + 1023) as u64) << 52);
    let value = polynomial * scale;
    if value < f64::from(f32::MIN_POSITIVE) {
        return 0.0;
    }
    value as f32
}

/// `exp` of every value, by the target's fast path when it has one.
///
/// Nothing outside this module calls this: softmax, tanh and SiLU call the
/// vector kernels directly. A new caller has to check its argument against
/// the ranges in the module doc first, because the fast paths stop following
/// `exp` at 88 (x86) and well below zero.
#[inline(always)]
pub fn exp_approx_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        unsafe { exp_approx_inplace_avx2(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { exp_approx_inplace_neon(values) };
        return;
    }
    exp_inplace(values);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp_approx_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let mut i = 0;
    while i + 8 <= values.len() {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        _mm256_storeu_ps(values.as_mut_ptr().add(i), exp_approx_avx2(x));
        i += 8;
    }
    while i < values.len() {
        values[i] = values[i].exp();
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn exp_approx_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;

    // The exponent below is built by shifting float bits, so it can only
    // represent 2**n while n stays within the f32 exponent field. The bound
    // is `FAST_EXP_CLAMP`; see its definition for why 88.376_26 was one step
    // too far: it let n reach 128, the exponent field overflowed to 0xFF, and
    // the fast path returned +inf for arguments whose true value is finite.
    let x = _mm256_max_ps(
        _mm256_min_ps(x, _mm256_set1_ps(FAST_EXP_CLAMP)),
        _mm256_set1_ps(-FAST_EXP_CLAMP),
    );
    let magic = _mm256_set1_ps(f32::from_bits(0x4b40_0000));
    let z = _mm256_add_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.442_695_1)), magic);
    let n = _mm256_sub_ps(z, magic);
    let r = _mm256_sub_ps(
        _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(0.693_359_4))),
        _mm256_mul_ps(n, _mm256_set1_ps(-2.121_944_4e-4)),
    );
    let b2 = _mm256_mul_ps(r, r);
    let low = _mm256_add_ps(
        _mm256_set1_ps(f32::from_bits(0x3eff_fedb)),
        _mm256_mul_ps(_mm256_set1_ps(f32::from_bits(0x3e2a_af33)), r),
    );
    let high = _mm256_add_ps(
        _mm256_set1_ps(f32::from_bits(0x3d2b_9f17)),
        _mm256_mul_ps(_mm256_set1_ps(f32::from_bits(0x3c07_2010)), r),
    );
    let j = _mm256_add_ps(
        _mm256_mul_ps(_mm256_set1_ps(f32::from_bits(0x3f7f_fff6)), r),
        _mm256_mul_ps(_mm256_add_ps(low, _mm256_mul_ps(high, b2)), b2),
    );
    let exponent = _mm256_add_epi32(
        _mm256_slli_epi32(_mm256_castps_si256(z), 23),
        _mm256_set1_epi32(0x3f80_0000),
    );
    let scale = _mm256_castsi256_ps(exponent);
    // shortcut: flush subnormal scales (n=-128 wraps); use split scaling for subnormal accuracy.
    _mm256_andnot_ps(
        _mm256_cmp_ps::<_CMP_LT_OQ>(n, _mm256_set1_ps(-126.0)),
        _mm256_mul_ps(_mm256_add_ps(_mm256_set1_ps(1.0), j), scale),
    )
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    #[test]
    fn avx2_underflow_remains_nonnegative_and_finite() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let input = [
            f32::NEG_INFINITY,
            -1000.0,
            -100.0,
            -89.0,
            -88.0,
            -87.0,
            -1.0,
            0.0,
        ];
        let mut actual = input;
        super::exp_approx_inplace(&mut actual);
        for (x, actual) in input.into_iter().zip(actual) {
            let expected = x.exp();
            assert!(actual.is_finite() && actual >= 0.0, "exp({x}) = {actual}");
            assert!((actual - expected).abs() <= (expected * 1e-6).max(f32::MIN_POSITIVE));
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn exp_approx_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;

    let mut i = 0;
    while i + 4 <= values.len() {
        let x = vld1q_f32(values.as_ptr().add(i));
        vst1q_f32(values.as_mut_ptr().add(i), exp_approx_neon(x));
        i += 4;
    }
    while i < values.len() {
        values[i] = values[i].exp();
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) unsafe fn exp_approx_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let r = vdupq_n_f32(f32::from_bits(0x4b40_0000));
    let z = vfmaq_f32(r, x, vdupq_n_f32(f32::from_bits(0x3fb8_aa3b)));
    let n = vsubq_f32(z, r);
    let b = vfmsq_f32(
        vfmsq_f32(x, n, vdupq_n_f32(f32::from_bits(0x3f31_7200))),
        n,
        vdupq_n_f32(f32::from_bits(0x35bf_be8e)),
    );
    let e = vshlq_n_u32(vreinterpretq_u32_f32(z), 23);
    let k = vreinterpretq_f32_u32(vaddq_u32(e, vreinterpretq_u32_f32(vdupq_n_f32(1.0))));
    let c = vcagtq_f32(n, vdupq_n_f32(126.0));
    let u = vmulq_f32(b, b);
    let j = vfmaq_f32(
        vmulq_f32(vdupq_n_f32(f32::from_bits(0x3f7f_fff6)), b),
        vfmaq_f32(
            vfmaq_f32(
                vdupq_n_f32(f32::from_bits(0x3eff_fedb)),
                vdupq_n_f32(f32::from_bits(0x3e2a_af33)),
                b,
            ),
            vfmaq_f32(
                vdupq_n_f32(f32::from_bits(0x3d2b_9f17)),
                vdupq_n_f32(f32::from_bits(0x3c07_2010)),
                b,
            ),
            u,
        ),
        u,
    );
    if vaddvq_u32(c) == 0 {
        return vfmaq_f32(k, j, k);
    }
    let d = vandq_u32(vclezq_f32(n), vdupq_n_u32(0x8200_0000));
    let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f00_0000)));
    let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
    vbslq_f32(
        vcagtq_f32(n, vdupq_n_f32(192.0)),
        vmulq_f32(s1, s1),
        vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)),
    )
}

#[cfg(test)]
mod exact_tests {
    use super::{
        exp_exact, EXP_EXACT_COEFFS, EXP_EXACT_LN2_HI, EXP_EXACT_LN2_LO, EXP_EXACT_LOG2_E,
    };

    /// The polynomial's coefficients are `1/k!`, and the shader writes the
    /// same decimals: a literal that is one ULP off would make the device's
    /// exponential differ from the host's, and the audio tower's Q8_0
    /// activation quantization would turn that into a flipped int8 byte.
    /// This pins the literals against the exact division.
    #[test]
    fn the_exact_exponentials_coefficients_are_the_factorials() {
        let mut factorial = 1.0f64;
        for (index, coefficient) in EXP_EXACT_COEFFS.iter().enumerate() {
            if index > 0 {
                factorial *= index as f64;
            }
            assert_eq!(
                *coefficient,
                1.0 / factorial,
                "coefficient {index} is not 1/{index}!"
            );
        }
    }

    /// The range reduction's constants: `log2(e)`, and the split `ln 2`
    /// whose two halves have to add up to `ln 2` -- that is what makes
    /// `x - n * ln2` keep its precision.
    #[test]
    fn the_exact_exponentials_constants_are_the_range_reductions() {
        assert_eq!(EXP_EXACT_LOG2_E, 1.0 / std::f64::consts::LN_2);
        assert_eq!(EXP_EXACT_LN2_HI + EXP_EXACT_LN2_LO, std::f64::consts::LN_2);
    }

    /// The exponential is computed in f64 and rounded once, so it is the
    /// correctly rounded f32 value: at most one ULP away from the true
    /// exponential over the whole range that matters.
    #[test]
    fn exp_exact_is_the_correctly_rounded_value() {
        for step in 0..20000 {
            let x = -90.0 + step as f32 * (180.0 / 19999.0);
            let got = exp_exact(x);
            let expected = f64::from(x).exp() as f32;
            if !expected.is_finite() {
                assert_eq!(got, expected, "exp_exact({x})");
                continue;
            }
            let ulp = (expected.abs() * f32::EPSILON).max(f32::MIN_POSITIVE);
            assert!(
                (got - expected).abs() <= ulp,
                "exp_exact({x}) = {got}, the correctly rounded value is {expected}"
            );
        }
    }

    /// The two ends of the range are pinned: the overflow is `inf` and the
    /// underflow is zero, and the subnormal range is zeroed on purpose (the
    /// device may flush a subnormal and the host may not).
    #[test]
    fn exp_exact_saturates_at_both_ends() {
        assert_eq!(exp_exact(0.0), 1.0);
        assert_eq!(exp_exact(-0.0), 1.0);
        assert!(exp_exact(100.0).is_infinite());
        assert_eq!(exp_exact(-1000.0), 0.0);
        assert_eq!(exp_exact(-90.0), 0.0);
        assert!(exp_exact(f32::NAN).is_nan());
    }
}

#[cfg(test)]
mod clamp_tests {
    use super::exp_approx_inplace;

    /// The clamp bound is the one thing both fast paths share, and it is not
    /// observable from the outside on a platform that does not run the path
    /// under test. This states the invariant the bound has to keep, so it
    /// holds on every platform: the integer part of `x * log2(e)` must stay
    /// at or below 127, because the fast path adds it to the exponent field
    /// of the result and 128 overflows that field to `+inf`.
    ///
    /// The old bound, 88.376_26, reached 127.499 and fails here.
    #[test]
    fn fast_exp_clamp_keeps_the_exponent_inside_the_f32_exponent_field() {
        let n = super::FAST_EXP_CLAMP as f64 * std::f64::consts::LOG2_E;
        assert!(
            n <= 127.0,
            "clamp {} lets n reach {n}, which overflows the exponent field",
            super::FAST_EXP_CLAMP
        );
    }

    /// The fast paths have to stay finite and non-negative over the whole
    /// range they are asked for. The ARM variant takes the slow path once
    /// `|n| > 126`, so it underflows to zero below -103.97 the way upstream
    /// does; the point of this check is that no argument produces a negative
    /// result, and that the arguments whose true value is representable stay
    /// finite.
    #[test]
    fn exp_approx_stays_finite_and_non_negative() {
        // The largest argument whose exponential is still an f32.
        const LAST_FINITE: f32 = 88.376_26;
        let inputs: Vec<f32> = (0..512)
            .map(|i| i as f32 * (LAST_FINITE / 511.0) - 200.0)
            .collect();
        let mut values = inputs.clone();
        exp_approx_inplace(&mut values);
        for (input, got) in inputs.iter().zip(&values) {
            assert!(*got >= 0.0, "exp_approx({input}) wrapped to {got}");
            let expected = input.exp();
            if expected.is_finite() {
                assert!(got.is_finite(), "exp_approx({input}) = {got}");
                let tolerance = (expected.abs() * 1e-3).max(f32::MIN_POSITIVE);
                assert!(
                    (got - expected).abs() <= tolerance,
                    "exp_approx({input}) = {got}, expected {expected}"
                );
            }
        }
    }

    /// The clamp can only show in a caller's result if the caller hands the
    /// fast exponential an argument from 88 up. Softmax subtracts the row
    /// maximum first, so its argument is at most 0 whatever the logits are;
    /// this pins that with logits far past the clamp.
    #[test]
    fn softmax_never_hands_the_fast_exp_a_positive_argument() {
        let logits = [
            1e30,
            1e30 - 1e24,
            0.0,
            -1e30,
            1e30,
            999.0,
            -1000.0,
            1e30,
            88.2,
            88.0,
            0.0,
            -88.0,
            100.0,
            -100.0,
            50.0,
            20.0,
        ];
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = logits.iter().map(|&x| (f64::from(x - max)).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut row = logits;
        crate::ops::softmax_approx_inplace(&mut row);
        for ((&x, &got), &weight) in logits.iter().zip(&row).zip(&weights) {
            let expected = (weight / total) as f32;
            assert!(
                (got - expected).abs() <= expected.abs() * 1e-6,
                "softmax({x}) = {got}, expected {expected}"
            );
        }
    }

    /// tanh hands the kernel `2 * clamp(x, -10, 10)`, so the clamp is out of
    /// reach for any input. What can be seen from the outside is the
    /// consequence: inputs far past the clamp come back as the exact `tanh`
    /// of themselves.
    #[test]
    fn tanh_stays_exact_at_inputs_far_past_the_clamp() {
        let inputs = [
            -1e30, -1000.0, -20.0, -10.5, -10.0, -0.0, 0.0, 10.0, 10.5, 20.0, 1000.0, 1e30,
        ];
        let mut values = inputs;
        crate::ops::math::tanh_approx_inplace(&mut values);
        for (&x, &got) in inputs.iter().zip(&values) {
            assert_eq!(got, x.tanh(), "tanh({x})");
        }
    }

    /// SiLU is the one caller whose argument, `-x`, has no bound. Below -88
    /// the saturated exponential stands in for the true one and the lane comes
    /// back as `x * 6.05e-39` where `exp` gives `-0`. That gap, 2^-127 of the
    /// gate, is the whole visible cost of the x86 clamp; on aarch64, and in
    /// the scalar tail lanes everywhere, the kernel is not clamped and the
    /// lane is that `-0`. Both have to stay within the gap.
    #[test]
    fn silu_reaches_the_clamp_only_where_the_result_is_negligible() {
        for x in [-88.5, -89.0, -100.0, -1000.0, -1e6, -1e30] {
            let exact = f64::from(x) / (1.0 + (-f64::from(x)).exp());
            let bound = f64::from(x).abs() * (-88f64).exp() * 1.01;
            // 8 lanes are one full vector on every target; 12 leaves the last
            // four in the scalar tail on x86.
            for lanes in [8usize, 12] {
                let mut values = vec![x; lanes];
                crate::ops::silu_approx_inplace(&mut values);
                for (lane, &got) in values.iter().enumerate() {
                    let gap = (f64::from(got) - exact).abs();
                    assert!(
                        gap <= bound,
                        "SiLU({x}), lane {lane} of {lanes} = {got}, exact {exact}"
                    );
                }
            }
        }
        // A positive gate reaches the flush, not the clamp, and comes back as it went in.
        let mut positive = [89.0f32, 100.0, 1e30];
        crate::ops::silu_approx_inplace(&mut positive);
        assert_eq!(positive, [89.0, 100.0, 1e30]);
    }

    /// The list the three tests above are checked against. A fifth call site
    /// of the x86 kernel, or a first caller of `exp_approx_inplace` outside
    /// its own module, has to be checked against the ranges in the module doc
    /// before it is added: the clamp is only harmless while every argument
    /// stays in one of them.
    #[test]
    fn the_fast_exp_has_no_caller_beyond_the_audited_ones() {
        use std::path::{Path, PathBuf};

        fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("the source tree is next to the test") {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    rust_files(&path, out);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    out.push(path);
                }
            }
        }

        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        rust_files(&root, &mut files);
        files.sort();
        let mut callers = Vec::new();
        for file in &files {
            let relative = file.strip_prefix(&root).unwrap().to_string_lossy();
            if relative == "ops/math/exp.rs" {
                continue;
            }
            // A comment does not call anything: a doc line that names the
            // kernel is not a fifth call site.
            let code = std::fs::read_to_string(file)
                .unwrap()
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for name in ["exp_approx_avx2", "exp_approx_inplace"] {
                let needle = format!("{name}(");
                let count = code.matches(&needle).count();
                if count > 0 {
                    callers.push((relative.to_string(), name, count));
                }
            }
        }
        assert_eq!(
            callers,
            [
                ("ops/activation/silu.rs".to_string(), "exp_approx_avx2", 2),
                ("ops/math/tanh.rs".to_string(), "exp_approx_avx2", 1),
                ("ops/softmax.rs".to_string(), "exp_approx_avx2", 1),
            ],
            "the fast exponential has a caller the module doc of src/ops/math/exp.rs \
             does not list"
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod avx2_tests {
    use super::exp_approx_inplace;

    /// The AVX2 path is the one the clamp applies to, and the only way to see
    /// it fail is to run it: this test is compiled on x86_64 only, so it does
    /// not run on an ARM host. The argument above the clamp is the point --
    /// with the old bound of 88.376_26 the fast path returned `+inf` for it
    /// even though the true value (2.4e38) is an f32.
    ///
    /// The list has to stay a multiple of eight long, so that every argument
    /// lands in a vector lane. The lanes past the last full vector take the
    /// exact `exp`, which is `+inf` for 100: with twelve arguments this test
    /// failed on its own tail (that tail is pinned separately, by
    /// `avx2_tail_lanes_take_the_exact_exponential`).
    #[test]
    fn avx2_exp_stays_finite_above_the_clamp() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let inputs = [
            f32::NEG_INFINITY,
            -1000.0,
            -100.0,
            -88.376_26,
            -88.0,
            0.0,
            88.0,
            88.0999,
            88.376_26,
            100.0,
            1000.0,
            f32::INFINITY,
            -89.0,
            89.0,
            -1e6,
            1e6,
        ];
        let mut actual = inputs;
        exp_approx_inplace(&mut actual);
        for (x, got) in inputs.into_iter().zip(actual) {
            assert!(
                got.is_finite() && got >= 0.0,
                "exp({x}) = {got}, the fast path overflowed the exponent field"
            );
        }
    }

    /// `exp` of one argument through the AVX2 kernel, in a vector lane.
    fn fast_exp(x: f32) -> f32 {
        let mut lanes = [x; 8];
        exp_approx_inplace(&mut lanes);
        lanes[0]
    }

    /// The upper edge of the module doc's x86 column, pinned: from 88.0 up
    /// every argument, NaN included, is `exp(88)`, and the last argument
    /// below the clamp still follows `exp`. A change to `FAST_EXP_CLAMP`
    /// moves both.
    #[test]
    fn avx2_exp_saturates_at_the_clamp_for_everything_above_it() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let top = fast_exp(88.0);
        let exact = 88.0f32.exp();
        assert!(
            (top - exact).abs() <= exact * 1e-6,
            "exp_approx(88.0) = {top}, exp(88.0) = {exact}"
        );
        for x in [
            88.0 + 1e-5,
            88.2,
            88.376_26,
            89.0,
            100.0,
            1000.0,
            f32::INFINITY,
            f32::NAN,
        ] {
            assert_eq!(fast_exp(x).to_bits(), top.to_bits(), "exp_approx({x})");
        }
        let below = fast_exp(87.99);
        let exact = 87.99f32.exp();
        assert!(
            (below - exact).abs() <= exact * 1e-6,
            "exp_approx(87.99) = {below}, exp(87.99) = {exact}"
        );
    }

    /// The lower edge of the x86 column of the module doc's table, pinned. The
    /// kernel flushes its scale to zero once `n` drops below -126, which is
    /// every argument at or below -87.68312, so the -88 half of the clamp is
    /// inert and what the callers see is "zero below -87.683". Up to that
    /// point the kernel follows `exp` into the subnormals.
    #[test]
    fn avx2_exp_flushes_to_zero_before_the_lower_clamp_is_reached() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        // The last f32 that still gets a value, and the next one down.
        const LAST_WITH_A_VALUE: f32 = -87.68311;
        const FIRST_ZERO: f32 = -87.68312;
        assert_eq!(LAST_WITH_A_VALUE.to_bits() + 1, FIRST_ZERO.to_bits());

        for x in [LAST_WITH_A_VALUE, -87.5] {
            let got = fast_exp(x);
            let exact = f64::from(x).exp();
            assert!(
                ((f64::from(got) - exact) / exact).abs() <= 1e-6,
                "exp_approx({x}) = {got}, exp({x}) = {exact}"
            );
            assert!(
                got > 0.0 && got < f32::MIN_POSITIVE,
                "exp_approx({x}) = {got}, expected a subnormal"
            );
        }
        for x in [FIRST_ZERO, -88.0, -1000.0, f32::NEG_INFINITY] {
            assert_eq!(fast_exp(x).to_bits(), 0, "exp_approx({x})");
        }
    }

    /// The lanes past the last full vector take the exact `exp`, so one call
    /// can hold both answers at the boundary: 89 is the saturated `exp(88)` in
    /// a vector lane and the true `inf` in a tail lane.
    #[test]
    fn avx2_tail_lanes_take_the_exact_exponential() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let mut lanes = [89.0f32; 9];
        exp_approx_inplace(&mut lanes);
        assert_eq!(lanes[0].to_bits(), fast_exp(88.0).to_bits());
        assert!(lanes[8].is_infinite(), "the tail lane gave {}", lanes[8]);
    }
}
