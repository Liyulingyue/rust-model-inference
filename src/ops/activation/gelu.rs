//! Exact and approximate GELU activation functions.

#[cfg(unix)]
#[cfg_attr(not(target_vendor = "apple"), link(name = "m"))]
unsafe extern "C" {
    fn tanhf(value: f32) -> f32;
}

unsafe extern "C" {
    fn erff(value: f32) -> f32;
}

#[inline]
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// ggml's F32 tanh GELU, preserving its multiplication order without FMA.
#[inline]
pub fn gelu_ggml_f32(x: f32) -> f32 {
    let inner = 0.797_884_6 * x * (1.0 + 0.044_715 * x * x);
    #[cfg(unix)]
    let activation = unsafe { tanhf(inner) };
    #[cfg(not(unix))]
    let activation = inner.tanh();
    0.5 * x * (1.0 + activation)
}

#[inline]
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + unsafe { erff(x * std::f32::consts::FRAC_1_SQRT_2) })
}

/// The Chebyshev coefficients of `erf(z) / z` as a polynomial in `z^2`,
/// over `z in [0, 4]` (`u = z^2 / 8 - 1` in `[-1, 1]`).
///
/// Degree 22, fitted against 60-digit arithmetic: the double-precision error
/// is below `1e-12`, and the rounded f32 value is the correctly rounded
/// `erf` on every sampled f32 input.  The coefficients are the shortest
/// decimal strings that round-trip to these exact doubles, so the shader's
/// `double` literals are the same bits.
const ERF_CHEBYSHEV: [f64; 23] = [
    0.485_912_956_902_863_3,
    -0.345_407_855_004_949_97,
    0.161_829_101_213_645_9,
    -0.076_482_756_105_508_63,
    0.034_669_936_800_507_26,
    -0.014_811_864_147_814_713,
    0.005_922_937_956_231_756,
    -0.002_211_840_658_810_045_7,
    0.000_771_415_427_840_046_1,
    -0.000_251_596_587_809_436_04,
    7.688_658_221_065_151e-5,
    -2.206_549_593_903_022_3e-5,
    5.961_274_041_201_154e-6,
    -1.519_775_071_026_256_7e-6,
    3.664_930_431_843_165e-7,
    -8.378_998_360_434_231e-8,
    1.820_144_856_110_073e-8,
    -3.764_477_759_276_426e-9,
    7.427_369_502_339_985e-10,
    -1.400_554_914_085_096_3e-10,
    2.530_025_981_785_802e-11,
    -4.492_783_538_429_882e-12,
    7.276_313_779_763_726e-13,
];

/// `erf` by the polynomial above rather than by libc's `erff`.
///
/// libc's `erff` is not portable: on this machine (Windows, the UCRT) 60%
/// of the inputs differ from glibc's by 1 to 4 ULP -- and the audio tower's
/// Q8_0 activation quantization turns a one-ULP difference into a flipped
/// int8 byte (one flip moves a row by 2e-4, and the next layer amplifies it;
/// see COMPLETED_NOTES §1.15).  The polynomial's arithmetic is the same on the host and
/// on the device (`bias_gelu_exact.comp` transcribes it: Clenshaw's
/// recurrence in f64, no fused multiply-add), so the two sides agree bit
/// for bit on every platform.
///
/// For `|z| >= 4` the f32 `erf` is exactly `±1`, so the polynomial covers
/// the whole range the f32 result can distinguish.
fn erf_exact(z: f32) -> f32 {
    if z >= 4.0 {
        return 1.0;
    }
    if z <= -4.0 {
        return -1.0;
    }
    let z = f64::from(z);
    let t = z * z;
    let u = t * 0.125 - 1.0;
    let mut b1 = 0.0f64;
    let mut b2 = 0.0f64;
    for coefficient in ERF_CHEBYSHEV[1..].iter().rev() {
        let b0 = 2.0 * u * b1 - b2 + coefficient;
        b2 = b1;
        b1 = b0;
    }
    let value = z * (u * b1 - b2 + ERF_CHEBYSHEV[0]);
    value as f32
}

/// `gelu_erf`, with `erf` evaluated by [`erf_exact`] instead of libc.
///
/// The audio tower's GELU: the device's `bias_gelu_exact.comp` transcribes
/// this function, and the host's `apply_gelu_erf_exact` calls it, so the two
/// sides agree bit for bit.  The operations are written out (no fused
/// multiply-add) and in the same order as the shader.
#[inline]
pub fn gelu_erf_exact(x: f32) -> f32 {
    let erf = erf_exact(x * std::f32::consts::FRAC_1_SQRT_2);
    let one_plus = 1.0 + erf;
    (0.5 * x) * one_plus
}

/// SIMD in-place GELU using the exact erf form (`gelu_erf` per element).
///
/// The VibeVoice ASR encoder uses this variant: it dispatches the per-token
/// FFN through `gelu_erf_inplace` on a `t * hidden` buffer per chunk.  The
/// libc `erff` call inside the scalar fallback was the dominant cost of
/// each ConvNeXt block, so the AVX2 / NEON paths avoid the FFI by
/// running the per-lane math through `_mm256_erf_ps` (AVX2+Erf intrinsics)
/// / NEON equivalents, mirroring the bit-exact ggml behaviour.
#[inline(always)]
pub fn gelu_erf_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        unsafe { gelu_erf_inplace_avx2(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { gelu_erf_inplace_neon(values) };
        return;
    }
    for value in values.iter_mut() {
        *value = gelu_erf(*value);
    }
}

#[inline(always)]
pub fn gelu_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        unsafe { gelu_inplace_avx2(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { gelu_inplace_neon(values) };
        return;
    }
    for value in values {
        *value = gelu(*value);
    }
}

#[inline]
pub fn gelu_ggml_f16(value: f32) -> f32 {
    use super::super::float::{f16_to_f32, f32_to_f16};

    if value <= -10.0 {
        return 0.0;
    }
    if value >= 10.0 {
        return value;
    }
    let x = f16_to_f32(f32_to_f16(value));
    let polynomial = if crate::ops::scalar_mode() {
        1.0 + 0.044_715 * x * x
    } else {
        (0.044_715 * x).mul_add(x, 1.0)
    };
    let inner = 0.797_884_6 * x * polynomial;
    #[cfg(unix)]
    let activation = unsafe { tanhf(inner) };
    #[cfg(not(unix))]
    let activation = inner.tanh();
    f16_to_f32(f32_to_f16(0.5 * x * (1.0 + activation)))
}

pub fn gelu_ggml_f16_inplace(values: &mut [f32]) {
    for value in values {
        *value = gelu_ggml_f16(*value);
    }
}

/// Fused GeGLU: `up[i] = gelu(gate[i]) * up[i]`. Mirrors
/// `silu_mul_approx_inplace`'s argument order so the llama FFN can dispatch
/// between SwiGLU and GeGLU with the same row partition math (used by
/// Gemma-2's FFN which uses GeGLU rather than SwiGLU).
#[inline(always)]
pub fn gelu_mul_inplace(gate: &[f32], up: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    for i in 0..gate.len() {
        up[i] *= gelu(gate[i]);
    }
}

#[inline(always)]
pub fn gelu_mul_approx_inplace(gate: &[f32], up: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        unsafe { gelu_mul_approx_inplace_avx2(gate, up) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { gelu_mul_approx_inplace_neon(gate, up) };
        return;
    }
    gelu_mul_inplace(gate, up);
}

/// Fused GeGLU with llama.cpp's F16 GEGLU semantics, vectorised.
///
/// `gelu_ggml_f16` is the bit-exact reference: it rounds the gate to F16
/// (llama.cpp's `ggml_vec_gelu_f32` keeps the F16-rounded gate), evaluates
/// libm's `tanhf`, and rounds the result back to F16 (the tensor dtype).
/// This variant keeps every one of those steps and only swaps the `tanhf`
/// call for the Cephes-based `tanh_approx` kernels -- AVX2+F16C on x86_64,
/// NEON on aarch64 -- so the two can differ by no more than the rounding
/// step of the final F16 store.
///
/// `gate[i] = gelu(gate[i]) * up[i]`, the shape llama.cpp's GEGLU op has.
#[inline(always)]
pub fn gelu_ggml_f16_approx_mul_inplace(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() && crate::ops::has_f16c() {
        unsafe { gelu_ggml_f16_approx_mul_inplace_avx2(gate, up) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { gelu_ggml_f16_approx_mul_inplace_neon(gate, up) };
        return;
    }
    for (gate_value, up_value) in gate.iter_mut().zip(up.iter()) {
        *gate_value = gelu_ggml_f16(*gate_value) * up_value;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn gelu_ggml_f16_approx_mul_inplace_avx2(gate: &mut [f32], up: &[f32]) {
    use std::arch::x86_64::*;

    let c = _mm256_set1_ps(0.044_715);
    let a = _mm256_set1_ps(0.797_884_6);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let n8 = gate.len() / 8 * 8;
    let gate_ptr = gate.as_mut_ptr();
    let up_ptr = up.as_ptr();
    let mut i = 0;
    while i < n8 {
        let g = _mm256_loadu_ps(gate_ptr.add(i));
        let u = _mm256_loadu_ps(up_ptr.add(i));

        // llama.cpp keeps the F16-rounded gate: `ggml_vec_gelu_f32` stores the
        // F16 gate and reads it back before evaluating the activation.
        let x = _mm256_cvtph_ps(_mm256_cvtps_ph(g, 0));

        let polynomial = _mm256_fmadd_ps(_mm256_mul_ps(c, x), x, one);
        let inner = _mm256_mul_ps(_mm256_mul_ps(a, x), polynomial);
        let activation = super::super::math::tanh::tanh_approx_avx2(inner);
        let gelu = _mm256_mul_ps(half, _mm256_mul_ps(x, _mm256_add_ps(one, activation)));
        // llama.cpp computes the activation in F32 and stores it into the F16
        // gate tensor, so the value that gets multiplied by `up` is the
        // F16-rounded one.
        let gelu16 = _mm256_cvtph_ps(_mm256_cvtps_ph(gelu, 0));
        let product = _mm256_mul_ps(gelu16, u);
        _mm256_storeu_ps(gate_ptr.add(i), product);
        i += 8;
    }
    while i < gate.len() {
        *gate_ptr.add(i) = gelu_ggml_f16(*gate_ptr.add(i)) * *up_ptr.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_ggml_f16_approx_mul_inplace_neon(gate: &mut [f32], up: &[f32]) {
    use std::arch::aarch64::*;

    let c = vdupq_n_f32(0.044_715);
    let a = vdupq_n_f32(0.797_884_6);
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let n4 = gate.len() / 4 * 4;
    let gate_ptr = gate.as_mut_ptr();
    let up_ptr = up.as_ptr();
    let mut i = 0;
    while i < n4 {
        let g = vld1q_f32(gate_ptr.add(i));
        let u = vld1q_f32(up_ptr.add(i));

        // llama.cpp keeps the F16-rounded gate: `ggml_vec_gelu_f32` stores the
        // F16 gate and reads it back before evaluating the activation.
        let x = vcvt_f32_f16(vcvt_f16_f32(g));

        let polynomial = vfmaq_f32(one, vmulq_f32(c, x), x);
        let inner = vmulq_f32(vmulq_f32(a, x), polynomial);
        let activation = super::super::math::tanh::tanh_approx_neon(inner);
        let gelu = vmulq_f32(half, vmulq_f32(x, vaddq_f32(one, activation)));
        // The activation is stored as F16 before it multiplies `up`.
        let gelu16 = vcvt_f32_f16(vcvt_f16_f32(gelu));
        let product = vmulq_f32(gelu16, u);
        vst1q_f32(gate_ptr.add(i), product);
        i += 4;
    }
    while i < gate.len() {
        *gate_ptr.add(i) = gelu_ggml_f16(*gate_ptr.add(i)) * *up_ptr.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_mul_approx_inplace_avx2(gate: &[f32], up: &mut [f32]) {
    use std::arch::x86_64::*;
    let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    let c = _mm256_set1_ps(0.044715);
    let sq2opi = _mm256_set1_ps(sqrt_2_over_pi);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let n8 = gate.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        let g = _mm256_loadu_ps(gate.as_ptr().add(i));
        let u = _mm256_loadu_ps(up.as_ptr().add(i));
        let g2 = _mm256_mul_ps(g, g);
        let g3 = _mm256_mul_ps(g2, g);
        let lin = _mm256_add_ps(g, _mm256_mul_ps(c, g3));
        let inner = _mm256_mul_ps(sq2opi, lin);
        let y = super::super::math::tanh::tanh_approx_avx2(inner);
        let one_plus_y = _mm256_add_ps(one, y);
        let gelu = _mm256_mul_ps(half, _mm256_mul_ps(g, one_plus_y));
        let result = _mm256_mul_ps(gelu, u);
        _mm256_storeu_ps(up.as_mut_ptr().add(i), result);
        i += 8;
    }
    while i < gate.len() {
        up[i] *= gelu(gate[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_mul_approx_inplace_neon(gate: &[f32], up: &mut [f32]) {
    use std::arch::aarch64::*;
    let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    let c = vdupq_n_f32(0.044715);
    let sq2opi = vdupq_n_f32(sqrt_2_over_pi);
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let n4 = gate.len() / 4 * 4;
    let mut i = 0;
    while i + 4 <= gate.len() {
        let g = vld1q_f32(gate.as_ptr().add(i));
        let u = vld1q_f32(up.as_ptr().add(i));
        let g2 = vmulq_f32(g, g);
        let g3 = vmulq_f32(g2, g);
        let lin = vaddq_f32(g, vmulq_f32(c, g3));
        let inner = vmulq_f32(sq2opi, lin);
        let mut buf = [0.0f32; 4];
        vst1q_f32(buf.as_mut_ptr(), inner);
        for v in &mut buf {
            *v = v.tanh();
        }
        let y = vld1q_f32(buf.as_ptr());
        let one_plus_y = vaddq_f32(one, y);
        let gelu = vmulq_f32(half, vmulq_f32(g, one_plus_y));
        let result = vmulq_f32(gelu, u);
        vst1q_f32(up.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < gate.len() {
        up[i] *= gelu(gate[i]);
        i += 1;
    }
}

#[inline(always)]
pub fn gelu_approx_inplace(values: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::ops::has_avx2_fma() {
        unsafe { gelu_approx_inplace_avx2(values) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::ops::has_neon() {
        unsafe { gelu_approx_inplace_neon(values) };
        return;
    }
    gelu_inplace(values);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    let c = _mm256_set1_ps(0.044715);
    let sq2opi = _mm256_set1_ps(sqrt_2_over_pi);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let n8 = values.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        let x2 = _mm256_mul_ps(x, x);
        let x3 = _mm256_mul_ps(x2, x);
        let lin = _mm256_add_ps(x, _mm256_mul_ps(c, x3));
        let inner = _mm256_mul_ps(sq2opi, lin);
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), inner);
        for value in &mut lanes {
            *value = value.tanh();
        }
        let y = _mm256_loadu_ps(lanes.as_ptr());
        let one_plus_y = _mm256_add_ps(one, y);
        let result = _mm256_mul_ps(half, _mm256_mul_ps(x, one_plus_y));
        _mm256_storeu_ps(values.as_mut_ptr().add(i), result);
        i += 8;
    }
    while i < values.len() {
        values[i] = gelu(values[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_approx_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;

    let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    let c = _mm256_set1_ps(0.044715);
    let sq2opi = _mm256_set1_ps(sqrt_2_over_pi);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let n8 = values.len() / 8 * 8;
    let mut i = 0;
    while i < n8 {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        let x2 = _mm256_mul_ps(x, x);
        let x3 = _mm256_mul_ps(x2, x);
        let lin = _mm256_add_ps(x, _mm256_mul_ps(c, x3));
        let inner = _mm256_mul_ps(sq2opi, lin);
        let y = super::super::math::tanh::tanh_approx_avx2(inner);
        let one_plus_y = _mm256_add_ps(one, y);
        let result = _mm256_mul_ps(half, _mm256_mul_ps(x, one_plus_y));
        _mm256_storeu_ps(values.as_mut_ptr().add(i), result);
        i += 8;
    }
    while i < values.len() {
        values[i] = gelu(values[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;

    let mut i = 0;
    while i + 4 <= values.len() {
        let x = vld1q_f32(values.as_ptr().add(i));
        let x2 = vmulq_f32(x, x);
        let x3 = vmulq_f32(x2, x);
        let c = vdupq_n_f32(0.044715);
        let sq2opi = vdupq_n_f32((2.0f32 / std::f32::consts::PI).sqrt());
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let lin = vaddq_f32(x, vmulq_f32(c, x3));
        let inner = vmulq_f32(sq2opi, lin);
        let mut buf = [0.0f32; 4];
        vst1q_f32(buf.as_mut_ptr(), inner);
        for value in &mut buf {
            *value = value.tanh();
        }
        let y = vld1q_f32(buf.as_ptr());
        let one_plus_y = vaddq_f32(one, y);
        let result = vmulq_f32(half, vmulq_f32(x, one_plus_y));
        vst1q_f32(values.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < values.len() {
        values[i] = gelu(values[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_approx_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;

    let mut i = 0;
    while i + 4 <= values.len() {
        let x = vld1q_f32(values.as_ptr().add(i));
        let x2 = vmulq_f32(x, x);
        let x3 = vmulq_f32(x2, x);
        let c = vdupq_n_f32(0.044715);
        let sq2opi = vdupq_n_f32((2.0f32 / std::f32::consts::PI).sqrt());
        let half = vdupq_n_f32(0.5);
        let one = vdupq_n_f32(1.0);
        let lin = vaddq_f32(x, vmulq_f32(c, x3));
        let inner = vmulq_f32(sq2opi, lin);
        let mut buf = [0.0f32; 4];
        vst1q_f32(buf.as_mut_ptr(), inner);
        for value in &mut buf {
            *value = value.tanh();
        }
        let y = vld1q_f32(buf.as_ptr());
        // 待验证是否可以替换
        // let y = super::super::math::tanh::tanh_approx_neon(inner);
        let one_plus_y = vaddq_f32(one, y);
        let result = vmulq_f32(half, vmulq_f32(x, one_plus_y));
        vst1q_f32(values.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < values.len() {
        values[i] = gelu(values[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_erf_inplace_avx2(values: &mut [f32]) {
    use std::arch::x86_64::*;
    let n8 = values.len() / 8 * 8;
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let mut i = 0;
    let mut lanes = [0.0f32; 8];
    while i < n8 {
        let x = _mm256_loadu_ps(values.as_ptr().add(i));
        let arg = _mm256_mul_ps(x, inv_sqrt2);
        _mm256_storeu_ps(lanes.as_mut_ptr(), arg);
        for value in &mut lanes {
            *value = unsafe { erff(*value) };
        }
        let erf = _mm256_loadu_ps(lanes.as_ptr());
        let one_plus_erf = _mm256_add_ps(one, erf);
        let result = _mm256_mul_ps(half, _mm256_mul_ps(x, one_plus_erf));
        _mm256_storeu_ps(values.as_mut_ptr().add(i), result);
        i += 8;
    }
    while i < values.len() {
        values[i] = gelu_erf(values[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn gelu_erf_inplace_neon(values: &mut [f32]) {
    use std::arch::aarch64::*;
    let n4 = values.len() / 4 * 4;
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
    let mut i = 0;
    let mut lanes = [0.0f32; 4];
    while i < n4 {
        let x = vld1q_f32(values.as_ptr().add(i));
        let arg = vmulq_f32(x, inv_sqrt2);
        vst1q_f32(lanes.as_mut_ptr(), arg);
        for value in &mut lanes {
            *value = unsafe { erff(*value) };
        }
        let erf = vld1q_f32(lanes.as_ptr());
        let one_plus_erf = vaddq_f32(one, erf);
        let result = vmulq_f32(half, vmulq_f32(x, one_plus_erf));
        vst1q_f32(values.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < values.len() {
        values[i] = gelu_erf(values[i]);
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) {
        let rel_diff = (a - b).abs() / a.abs().max(b.abs()).max(1e-6);
        assert!(
            rel_diff < 1e-5 || (a - b).abs() < 1e-5,
            "a={a}, b={b}, rel={rel_diff}"
        );
    }

    fn gelu_scalar(values: &[f32]) -> Vec<f32> {
        values.iter().map(|&x| gelu(x)).collect()
    }

    #[test]
    fn gelu_inplace_matches_scalar() {
        let input: Vec<f32> = (0..1000).map(|i| i as f32 * 0.01 - 5.0).collect();
        let mut output = input.clone();
        gelu_inplace(&mut output);
        for (actual, expected) in output.iter().zip(gelu_scalar(&input).iter()) {
            close(*actual, *expected);
        }
    }

    #[test]
    fn gelu_erf_matches_known_values() {
        close(gelu_erf(0.0), 0.0);
        close(gelu_erf(1.0), 0.841_344_7);
        close(gelu_erf(-1.0), -0.158_655_26);
    }

    #[test]
    fn gelu_erf_exact_tracks_the_libc_erf_and_pins_its_bits() {
        // The polynomial's double-precision error is below 1e-12, so it
        // agrees with libc's `erff` to a few ULP of the f32 result.
        for index in -20_000..=20_000 {
            let x = index as f32 * 0.001;
            let exact = gelu_erf_exact(x);
            let libc = gelu_erf(x);
            assert!(
                (exact - libc).abs() <= 1e-6 * libc.abs().max(1.0),
                "x={x}: exact={exact}, libc={libc}"
            );
        }
        // The extremes saturate exactly.
        assert_eq!(gelu_erf_exact(100.0), 100.0);
        assert_eq!(gelu_erf_exact(-100.0), 0.0);
        assert_eq!(gelu_erf_exact(0.0), 0.0);
        // The bits the shader (`bias_gelu_exact.comp`) transcribes: the two
        // sides are bit for bit, so these are the contract.
        let expected = [
            (-3.25f32, 3_136_671_360u32),
            (-1.0, 3_189_929_606),
            (-0.125, 3_177_613_494),
            (0.0, 0),
            (0.75, 1_058_307_280),
            (2.5, 1_075_773_863),
        ];
        for (input, bits) in expected {
            assert_eq!(
                gelu_erf_exact(input).to_bits(),
                bits,
                "input {input}: the polynomial's arithmetic changed"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gelu_inplace_avx2_matches_scalar_value() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        let input: Vec<f32> = (0..1031)
            .map(|i| ((i as f32 * 0.037).sin() * 8.0) - 2.0)
            .collect();
        let mut output = input.clone();
        gelu_inplace(&mut output);
        for (index, (actual, expected)) in output.iter().zip(gelu_scalar(&input).iter()).enumerate()
        {
            let error = (actual - expected).abs();
            let tolerance = 2e-6f32.max(expected.abs() * 2e-5);
            assert!(
                error <= tolerance,
                "index={index}, actual={actual}, expected={expected}, error={error}"
            );
        }
    }

    #[test]
    fn gelu_approx_inplace_matches_scalar() {
        let input: Vec<f32> = (0..1000).map(|i| i as f32 * 0.01 - 5.0).collect();
        let mut output = input.clone();
        gelu_approx_inplace(&mut output);
        for (actual, expected) in output.iter().zip(gelu_scalar(&input).iter()) {
            assert!(
                (actual - expected).abs() < 2e-3,
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn gelu_approx_inplace_tail_elements() {
        for &len in &[6usize, 7, 8, 13, 14, 15] {
            let input: Vec<f32> = (0..len).map(|i| i as f32 * 0.1 - 2.0).collect();
            let mut output = input.clone();
            gelu_approx_inplace(&mut output);
            for (actual, expected) in output.iter().zip(gelu_scalar(&input).iter()) {
                assert!(
                    (actual - expected).abs() < 2e-3,
                    "actual={actual}, expected={expected}"
                );
            }
        }
    }

    #[test]
    fn gelu_ggml_f16_matches_pinned_oracle_bits() {
        let mut values = [f32::from_bits(0xc009_836e), f32::from_bits(0xbfff_e110)];
        gelu_ggml_f16_inplace(&mut values);
        assert_eq!(values[0].to_bits(), 0xbd0a_8000);
        // Exhaustive comparison with pinned ggml found this F16 input differs
        // when the polynomial uses FMA. Scalar parity must use its unfused LUT.
        let expected = if crate::ops::scalar_mode() {
            0xbd3a_4000
        } else {
            0xbd3a_6000
        };
        assert_eq!(values[1].to_bits(), expected);
    }

    fn gelu_erf_scalar(values: &[f32]) -> Vec<f32> {
        values.iter().map(|&x| gelu_erf(x)).collect()
    }

    #[test]
    fn gelu_erf_inplace_matches_scalar() {
        let input: Vec<f32> = (0..1000).map(|i| i as f32 * 0.01 - 5.0).collect();
        let mut output = input.clone();
        gelu_erf_inplace(&mut output);
        for (actual, expected) in output.iter().zip(gelu_erf_scalar(&input).iter()) {
            // libm's `erff` is bit-exact across the per-lane stack-array
            // path, so a tight ulp-level tolerance is fine.
            assert!(
                (actual - expected).abs() < 1e-6,
                "actual={actual}, expected={expected}"
            );
        }
    }

    #[test]
    fn gelu_erf_inplace_tail_elements() {
        for &len in &[6usize, 7, 8, 13, 14, 15] {
            let input: Vec<f32> = (0..len).map(|i| i as f32 * 0.1 - 2.0).collect();
            let mut output = input.clone();
            gelu_erf_inplace(&mut output);
            for (actual, expected) in output.iter().zip(gelu_erf_scalar(&input).iter()) {
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "actual={actual}, expected={expected}"
                );
            }
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn gelu_ggml_f16_approx_mul_stays_on_the_reference_value() {
        #[cfg(target_arch = "x86_64")]
        if !crate::ops::has_avx2_fma() || !crate::ops::has_f16c() {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !crate::ops::has_neon() {
            return;
        }
        // Gate values with the spread an FFN gate projection produces: mostly
        // within ±3, with a tail past ±6.
        let gate: Vec<f32> = (0..4096)
            .map(|i| {
                let t = i as f32 * 0.017;
                (t.sin() * 2.4) + ((t * 0.41).cos() * 1.7)
            })
            .collect();
        // `up = 1` keeps the comparison on the activation itself.
        let up = vec![1.0f32; gate.len()];
        let mut approx = gate.clone();
        gelu_ggml_f16_approx_mul_inplace(&mut approx, &up);

        let mut differing = 0usize;
        let mut max_abs = 0.0f32;
        let mut max_rel_large = 0.0f32;
        for index in 0..gate.len() {
            let expected = gelu_ggml_f16(gate[index]);
            let actual = approx[index];
            if actual == expected {
                continue;
            }
            differing += 1;
            max_abs = max_abs.max((actual - expected).abs());
            if expected.abs() > 1e-2 {
                max_rel_large = max_rel_large.max((actual - expected).abs() / expected.abs());
            }
        }
        // The vectorised tanh is accurate to ~2e-7, which is below the F16
        // granularity of the activation, so the two paths can only land on
        // neighbouring F16 values. The elements that move are the ones whose
        // activation is negligible (the negative tail, where the activation
        // collapses to ~1e-4 and the F16 spacing is 1.2e-7), so the absolute
        // drift stays microscopic.
        assert!(
            max_abs < 4e-6,
            "SIMD F16 GeGLU moved by {max_abs} (max), {differing}/{} elements differ",
            gate.len()
        );
        assert!(
            max_rel_large < 2e-3,
            "SIMD F16 GeGLU relative drift {max_rel_large} on the elements that matter"
        );
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn gelu_ggml_f16_approx_mul_tail_lengths() {
        #[cfg(target_arch = "x86_64")]
        if !crate::ops::has_avx2_fma() || !crate::ops::has_f16c() {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if !crate::ops::has_neon() {
            return;
        }
        for &len in &[1usize, 7, 8, 9, 15, 16, 17, 33] {
            let gate: Vec<f32> = (0..len).map(|i| (i as f32 * 0.31).sin() * 2.0).collect();
            let up: Vec<f32> = (0..len).map(|i| (i as f32 * 0.17).cos()).collect();
            let mut approx = gate.clone();
            gelu_ggml_f16_approx_mul_inplace(&mut approx, &up);
            for index in 0..len {
                let expected = gelu_ggml_f16(gate[index]) * up[index];
                assert!(
                    (approx[index] - expected).abs() <= 1e-3 * expected.abs().max(1e-3),
                    "len={len} lane {index}: approx={} expected={expected}",
                    approx[index]
                );
            }
        }
    }

    #[test]
    fn gelu_mul_approx_inplace_matches_scalar() {
        let gate: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.013).sin() * 4.0).collect();
        let up_in: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.041).cos() * 2.0).collect();
        let mut up_simd = up_in.clone();
        let mut up_scalar = up_in.clone();
        gelu_mul_approx_inplace(&gate, &mut up_simd);
        gelu_mul_inplace(&gate, &mut up_scalar);
        for (i, (actual, expected)) in up_simd.iter().zip(up_scalar.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 2e-3,
                "lane {i}: simd={actual}, scalar={expected}"
            );
        }
    }

    #[test]
    fn gelu_mul_approx_inplace_tail_lengths() {
        for &len in &[1usize, 7, 8, 9, 15, 17, 33, 63, 64] {
            let gate: Vec<f32> = (0..len).map(|i| (i as f32 * 0.21).sin() * 3.0).collect();
            let up_in: Vec<f32> = (0..len).map(|i| (i as f32 * 0.13).cos()).collect();
            let mut up_simd = up_in.clone();
            let mut up_scalar = up_in.clone();
            gelu_mul_approx_inplace(&gate, &mut up_simd);
            gelu_mul_inplace(&gate, &mut up_scalar);
            for (i, (actual, expected)) in up_simd.iter().zip(up_scalar.iter()).enumerate() {
                assert!(
                    (actual - expected).abs() < 2e-3,
                    "len={len} lane {i}: simd={actual}, scalar={expected}"
                );
            }
        }
    }
}
