use super::super::has_avx2_fma;
use super::super::has_f16c;
use super::super::has_neon;
use super::super::{bf16_to_f32, f16_to_f32};
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use std::arch::asm;

#[inline(always)]
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[inline(always)]
fn dot_f32_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * b[i];
    }
    s
}

/// F32 dot with ggml's four-accumulator AVX reduction order.
pub(crate) fn dot_f32_ggml(a: &[f32], b: &[f32], n: usize) -> f32 {
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: the slices cover n elements and both CPU features were checked.
        return unsafe { dot_f32_ggml_avx2(a, b, n) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { dot_f32_neon(a, b, n) };
    }
    dot_f32_f64_acc(a, b, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_ggml_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut accumulators = [_mm256_setzero_ps(); 4];
    let mut i = 0;
    while i + 32 <= n {
        for (j, accumulator) in accumulators.iter_mut().enumerate() {
            let x = _mm256_loadu_ps(a.as_ptr().add(i + j * 8));
            let y = _mm256_loadu_ps(b.as_ptr().add(i + j * 8));
            *accumulator = _mm256_fmadd_ps(x, y, *accumulator);
        }
        i += 32;
    }
    let lanes = _mm256_add_ps(
        _mm256_add_ps(accumulators[0], accumulators[2]),
        _mm256_add_ps(accumulators[1], accumulators[3]),
    );
    let halves = _mm_add_ps(
        _mm256_castps256_ps128(lanes),
        _mm256_extractf128_ps(lanes, 1),
    );
    let pairs = _mm_hadd_ps(halves, halves);
    let mut sum = _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Same throughput as `dot_f32_avx2` but with **separate `mul` + `add`** instead of
/// FMA. Useful where the caller needs numerical behavior closer to the scalar
/// `sum += a[i] * b[i]` (e.g. vision encoders whose accumulated output feeds a
/// downstream LLM — FMA rounding drift can cascade through 20+ layers and
/// change token distributions enough to trigger spurious EOS).
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f32_avx2_non_fma(a: &[f32], b: &[f32], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        let prod = _mm256_mul_ps(va, vb);
        acc = _mm256_add_ps(acc, prod);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Same throughput as `dot_f32_neon` but with **separate `vmulq` + `vaddq`**
/// instead of FMA. Matches `dot_f32_avx2_non_fma` in spirit.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_neon_non_fma(a: &[f32], b: &[f32], n: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        let prod0 = vmulq_f32(vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
        let prod1 = vmulq_f32(
            vld1q_f32(a.as_ptr().add(i + 4)),
            vld1q_f32(b.as_ptr().add(i + 4)),
        );
        let prod2 = vmulq_f32(
            vld1q_f32(a.as_ptr().add(i + 8)),
            vld1q_f32(b.as_ptr().add(i + 8)),
        );
        let prod3 = vmulq_f32(
            vld1q_f32(a.as_ptr().add(i + 12)),
            vld1q_f32(b.as_ptr().add(i + 12)),
        );
        acc0 = vaddq_f32(acc0, prod0);
        acc1 = vaddq_f32(acc1, prod1);
        acc2 = vaddq_f32(acc2, prod2);
        acc3 = vaddq_f32(acc3, prod3);
        i += 16;
    }
    acc0 = vaddq_f32(acc0, acc2);
    acc1 = vaddq_f32(acc1, acc3);
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Bit-closer-to-scalar SIMD dot. See `dot_f32_avx2_non_fma` and
/// `dot_f32_neon_non_fma` for rationale.
pub fn dot_f32_exact(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { dot_f32_avx2_non_fma(a, b, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { dot_f32_neon_non_fma(a, b, n) };
        }
    }
    dot_f32_scalar(a, b, n)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot_f32_neon(a: &[f32], b: &[f32], n: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        acc0 = vfmaq_f32(
            acc0,
            vld1q_f32(a.as_ptr().add(i)),
            vld1q_f32(b.as_ptr().add(i)),
        );
        acc1 = vfmaq_f32(
            acc1,
            vld1q_f32(a.as_ptr().add(i + 4)),
            vld1q_f32(b.as_ptr().add(i + 4)),
        );
        acc2 = vfmaq_f32(
            acc2,
            vld1q_f32(a.as_ptr().add(i + 8)),
            vld1q_f32(b.as_ptr().add(i + 8)),
        );
        acc3 = vfmaq_f32(
            acc3,
            vld1q_f32(a.as_ptr().add(i + 12)),
            vld1q_f32(b.as_ptr().add(i + 12)),
        );
        i += 16;
    }
    acc0 = vaddq_f32(acc0, acc2);
    acc1 = vaddq_f32(acc1, acc3);
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

pub fn dot_f16_f32(a: &[f32], b_f16: &[u16], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && has_f16c() {
            return unsafe { dot_f16_f32_avx2(a, b_f16, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { dot_f16_f32_neon(a, b_f16, n) };
        }
    }
    let mut s = 0.0f32;
    for i in 0..n {
        s += a[i] * f16_to_f32(b_f16[i]);
    }
    s
}

/// GGML's native ARM F16 KV reduction. Retry overflow with wider sums.
pub(crate) fn dot_f16_kv(a: &[u16], b: &[u16], n: usize) -> f32 {
    assert!(n <= a.len() && n <= b.len());
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if n >= 32
        && n.is_multiple_of(32)
        && has_neon()
        // `dot_f16_half_neon` is `fmla .8h`, which needs FEAT_ASIMDHP. The
        // std macro cannot answer that: with `+fp16` on the command line it
        // is a constant `true` (see `ops::capability`).
        && crate::ops::capability::has_fp16_simd()
    {
        // SAFETY: both slices cover n elements, in full groups of 32.
        let sum = unsafe { dot_f16_half_neon(a.as_ptr(), b.as_ptr(), n) };
        if sum.is_finite() {
            return sum;
        }
        return a[..n]
            .iter()
            .zip(b)
            .map(|(&x, &y)| f16_to_f32(x) * f16_to_f32(y))
            .sum();
    }
    dot_f16(a, b, n)
}

pub fn dot_f16(a: &[u16], b: &[u16], n: usize) -> f32 {
    debug_assert!(a.len() >= n && b.len() >= n);
    // x86_64 SIMD: AVX2 + F16C converts 8 halfs to 8 f32 per `_mm256_cvtph_ps`,
    // then FMA accumulates. This is the hot path for Qwen3-TTS DAC conv1
    // (which uses F16 weights × F32 inputs, pre-quantized to F16 here).
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && has_f16c() && n >= 8 {
            return unsafe { dot_f16_avx2(a, b, n) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let (mut sum, tail_start) = {
        let prefix = n & !31;
        if f16_uses_neon_accumulators(n) {
            (
                f64::from(unsafe { dot_f16_neon(a.as_ptr(), b.as_ptr(), prefix) }),
                prefix,
            )
        } else {
            (0.0, 0)
        }
    };
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    let (mut sum, tail_start) = (0.0f64, 0usize);
    // ponytail: stable Rust has no usable aarch64 FP16 tail intrinsic here;
    // keep the remainder scalar and retain the 32-wide assembly fast path.
    for index in tail_start..n {
        sum += f64::from(f16_to_f32(a[index]) * f16_to_f32(b[index]));
    }
    sum as f32
}

/// AVX2 + F16C + FMA implementation of `dot_f16`.
///
/// `a` and `b` are both little-endian `u16` F16 arrays. Loads 8 elements at a
/// time via `_mm_loadu_si128` (treats as raw bytes), converts to FP32 lanes
/// with `_mm256_cvtph_ps`, then FMA accumulates. Mirrors the existing
/// `dot_f16_f16_bytes_avx2` for the case where both inputs are already
/// `u16`-aligned.
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f16_avx2(a: &[u16], b: &[u16], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i));
        let vb = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i) as *const __m128i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    // 4-element tail with `_mm_cvtph_ps` (SSE conversion of 4 F16).
    if i + 4 <= n {
        let va = _mm_cvtph_ps(_mm_loadl_epi64(a.as_ptr().add(i) as *const __m128i));
        let vb = _mm_cvtph_ps(_mm_loadl_epi64(b.as_ptr().add(i) as *const __m128i));
        let v = _mm_fmadd_ps(va, vb, _mm_setzero_ps());
        let tail = _mm_hsum_ps_4(v);
        let t = std::mem::transmute::<__m128, [f32; 4]>(tail);
        sum += t[0];
        i += 4;
    }
    while i < n {
        sum += f16_to_f32(a[i]) * f16_to_f32(b[i]);
        i += 1;
    }
    sum
}

pub(crate) fn f16_uses_neon_accumulators(n: usize) -> bool {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    return n >= 32 && has_neon() && f16_accumulators_available();
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        let _ = n;
        false
    }
}

/// Can the half-precision assembly behind the F16 dots run on this CPU?
///
/// Not `is_aarch64_feature_detected!`: with `+fp16` / `+fhm` on the command
/// line -- which is what the assembly needs to be assembled at all -- that
/// macro is a constant `true`, and a CPU without half-precision arithmetic
/// then takes the assembly and dies on it. `ops::capability` asks the kernel
/// instead. See its module docs.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn f16_accumulators_available() -> bool {
    if cfg!(feature = "ggml-f16-dot-parity") {
        // `fmla .8h` needs FEAT_ASIMDHP.
        crate::ops::capability::has_fp16_simd()
    } else {
        // `fmlal` needs FEAT_ASIMDFHM.
        crate::ops::capability::has_fp16_fml()
    }
}

pub fn dot_f16_f16_bytes(a: &[u16], b: &[u8], n: usize) -> f32 {
    debug_assert!(a.len() >= n && b.len() >= n * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && has_f16c() && n >= 16 {
            return unsafe { dot_f16_f16_bytes_avx2(a, b, n) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    let (mut sum, tail_start) = {
        let prefix = n & !31;
        if f16_uses_neon_accumulators(n) {
            (
                f64::from(unsafe { dot_f16_neon(a.as_ptr(), b.as_ptr().cast::<u16>(), prefix) }),
                prefix,
            )
        } else {
            (0.0, 0)
        }
    };
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    let (mut sum, tail_start) = (0.0f64, 0usize);
    for index in tail_start..n {
        let weight = u16::from_le_bytes(b[index * 2..index * 2 + 2].try_into().unwrap());
        sum += f64::from(f16_to_f32(a[index]) * f16_to_f32(weight));
    }
    sum as f32
}

/// F16 dot product matching ggml's four-accumulator AVX reduction order.
pub(crate) fn dot_f16_ggml(a: &[u16], b: &[u16], n: usize) -> f32 {
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(target_endian = "little")]
    return dot_f16_f16_bytes_ggml(a, bytemuck::cast_slice(b), n);
    #[cfg(not(target_endian = "little"))]
    dot_f16(a, b, n)
}

/// F16 dot product matching ggml's four-accumulator AVX reduction order.
pub(crate) fn dot_f16_f16_bytes_ggml(a: &[u16], b: &[u8], n: usize) -> f32 {
    debug_assert!(a.len() >= n && b.len() >= n * 2);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && has_f16c() && n >= 32 {
            return unsafe { dot_f16_f16_bytes_ggml_avx2(a, b, n) };
        }
    }
    dot_f16_f16_bytes(a, b, n)
}

/// AVX2 + F16C + FMA implementation of `dot_f16_f16_bytes`.
///
/// Both inputs are stored as `u16` (a) and packed 2-byte little-endian (b),
/// but `b` is read into 128-bit lanes via `_mm_loadu_si128` (which never
/// faults — it just reads raw bytes) and then converted to FP32 via
/// `_mm256_cvtph_ps` (F16C). Each iteration processes 8 elements.
#[cfg(target_arch = "x86_64")]
unsafe fn dot_f16_f16_bytes_avx2(a: &[u16], b: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i));
        let vb = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(i * 2) as *const __m128i));
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    // 4-element tail with `_mm_cvtph_ps` (SSE conversion of 4 F16).
    if i + 4 <= n {
        let va = _mm_cvtph_ps(_mm_loadl_epi64(a.as_ptr().add(i) as *const __m128i));
        let vb = _mm_cvtph_ps(_mm_loadl_epi64(b.as_ptr().add(i * 2) as *const __m128i));
        let v = _mm_fmadd_ps(va, vb, _mm_setzero_ps());
        let tail = _mm_hsum_ps_4(v);
        // extract the single F32 from the lowest lane of the 128-bit register
        let t = std::mem::transmute::<__m128, [f32; 4]>(tail);
        sum += t[0];
        i += 4;
    }
    while i < n {
        let weight = u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
        sum += f16_to_f32(a[i]) * f16_to_f32(weight);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot_f16_f16_bytes_ggml_avx2(a: &[u16], b: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 32 <= n {
        for (offset, acc) in [
            (0, &mut acc0),
            (8, &mut acc1),
            (16, &mut acc2),
            (24, &mut acc3),
        ] {
            let va = _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr().add(i + offset) as *const __m128i));
            let vb = _mm256_cvtph_ps(_mm_loadu_si128(
                b.as_ptr().add((i + offset) * 2) as *const __m128i
            ));
            *acc = _mm256_fmadd_ps(va, vb, *acc);
        }
        i += 32;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc2), _mm256_add_ps(acc1, acc3));
    let mut sum = f64::from(hsum_ps(acc));
    while i < n {
        let weight = u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
        sum += f64::from(f16_to_f32(a[i]) * f16_to_f32(weight));
        i += 1;
    }
    sum as f32
}

/// BF16 weight bytes × F32 input dot product.
///
/// `b` is the raw 2-byte-per-element BF16 weight matrix (per-row, n_in
/// elements per row); `a` is an F32 input vector of length `n_in`.
/// Returns the F32 dot product.
///
/// The AVX2 path packs 8 BF16 lanes per iteration (PMOVZX + SHL to
/// promote to F32 in the high half, then FMA). This is the
/// complement to `dot_f16_f16_bytes_avx2` for the BF16 case where the
/// activation stays in F32 and the weight is BF16.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn dot_bf16_f32(a: &[f32], b: &[u8], n: usize) -> f32 {
    debug_assert!(a.len() >= n);
    debug_assert!(b.len() >= n * 2);
    if has_avx2_fma() && n >= 8 {
        return unsafe { dot_bf16_f32_avx2(a, b, n) };
    }
    dot_bf16_f32_scalar(a, b, n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_bf16_f32_avx2(a: &[f32], b: &[u8], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let chunk = _mm_loadu_si128(b.as_ptr().add(i * 2) as *const __m128i);
        // Promote u16 → u32 (PMOVZX) then shift-left 16 to put the BF16
        // bits in the F32 high half. Reinterpret as F32 — the FMA sees
        // the exact BF16 value, just zero-extended.
        let bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(chunk), 16);
        let w = _mm256_castsi256_ps(bits);
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        acc = _mm256_fmadd_ps(w, x, acc);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    while i < n {
        let bits = u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
        sum += bf16_to_f32(bits) * a[i];
        i += 1;
    }
    sum
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
pub fn dot_bf16_f32(a: &[f32], b: &[u8], n: usize) -> f32 {
    debug_assert!(a.len() >= n);
    debug_assert!(b.len() >= n * 2);
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if !super::super::scalar_mode() && has_neon() && n >= 4 {
            return unsafe { dot_bf16_f32_neon(a, b, n) };
        }
    }
    dot_bf16_f32_scalar(a, b, n)
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_f32_neon(a: &[f32], b: &[u8], n: usize) -> f32 {
    use std::arch::aarch64::*;
    // Widen eight BF16 values up front, then fold them into a single
    // accumulator in ascending order. The widening (`vmovl_u16` + `vshlq`) is
    // the bottleneck of this loop, not the FMA, so hoisting it off the
    // dependency chain roughly triples throughput.
    //
    // The fold order is deliberately still strictly ascending and single
    // accumulator: autoregressive sampling turns any logit perturbation into a
    // different argmax at the top-k boundary and from there into a completely
    // different sample, so bitwise-stable accumulation is worth more here than
    // the extra throughput multiple accumulators would buy. Do not reassociate.
    unsafe fn widen(bf16: *const u8) -> std::arch::aarch64::float32x4_t {
        use std::arch::aarch64::*;
        let packed = vld1_u16(bf16.cast());
        vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(packed), 16))
    }
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0;
    // 16 elements per iteration: four widens issue independently, then the
    // FMA chain stays sequential in `acc` so the result matches the scalar
    // reference's ascending accumulation.
    while i + 16 <= n {
        let w0 = widen(b_ptr.add(i * 2));
        let w1 = widen(b_ptr.add(i * 2 + 8));
        let w2 = widen(b_ptr.add(i * 2 + 16));
        let w3 = widen(b_ptr.add(i * 2 + 24));
        acc = vfmaq_f32(acc, w0, vld1q_f32(a_ptr.add(i)));
        acc = vfmaq_f32(acc, w1, vld1q_f32(a_ptr.add(i + 4)));
        acc = vfmaq_f32(acc, w2, vld1q_f32(a_ptr.add(i + 8)));
        acc = vfmaq_f32(acc, w3, vld1q_f32(a_ptr.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        acc = vfmaq_f32(acc, widen(b_ptr.add(i * 2)), vld1q_f32(a_ptr.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        let bits = u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
        sum += bf16_to_f32(bits) * a[i];
        i += 1;
    }
    sum
}

#[inline]
pub fn dot_bf16_f32_4(input: &[f32], weight: &[u8], width: usize) -> [f32; 4] {
    assert!(width <= input.len() / 4 && width <= weight.len() / 2);
    // Empirical break-even on AVX2+FMA hosts: the 4-row shared-weight
    // helper wins over 4× single-row `dot_bf16_f32` only when the
    // amortized BF16→F32 promotion + 16-column FMA outweighs the loop
    // prologue. Microbenchmarks
    // (`tests/bench_yue4::bench_dot_bf16_f32_4_shared_vs_4single_*`)
    // show ~1.6× at width=1024 and ~2.0× at width≥3072, but ~0.7× at
    // width=256 because the per-call overhead dominates. The 512
    // threshold keeps small widths on the per-row fast path.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if has_neon() && width >= 4 {
        return unsafe { dot_bf16_f32_4_neon(input, weight, width) };
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() && width >= 512 {
        return unsafe { dot_bf16_f32_4_avx2(input, weight, width) };
    }
    std::array::from_fn(|row| dot_bf16_f32(&input[row * width..(row + 1) * width], weight, width))
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
unsafe fn dot_bf16_f32_4_neon(input: &[f32], weight: &[u8], width: usize) -> [f32; 4] {
    use std::arch::aarch64::*;

    let mut accumulators = [vdupq_n_f32(0.0); 4];
    let mut column = 0;
    while column + 4 <= width {
        let packed = vld1_u16(weight.as_ptr().add(column * 2).cast());
        let values = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(packed), 16));
        for row in 0..4 {
            accumulators[row] = vfmaq_f32(
                accumulators[row],
                values,
                vld1q_f32(input.as_ptr().add(row * width + column)),
            );
        }
        column += 4;
    }
    let mut sums = std::array::from_fn(|row| vaddvq_f32(accumulators[row]));
    while column < width {
        let value = bf16_to_f32(u16::from_le_bytes([
            weight[column * 2],
            weight[column * 2 + 1],
        ]));
        for row in 0..4 {
            sums[row] += value * input[row * width + column];
        }
        column += 1;
    }
    sums
}

/// 4-row BF16×F32 dot product with shared weight loads.
///
/// Mirror of [`dot_bf16_f32_4_neon`] for AVX2+FMA. Four independent
/// `_mm256` accumulators share one set of weight loads per 8-element
/// block, exactly the same structural choice as the NEON variant
/// (`accumulators[row] += weights * input[row * ..]`). Step width 8 =
/// AVX2 lane count; the AVX2 path saves 4× the weight loads versus
/// four independent `dot_bf16_f32` calls, which is the only point of
/// this helper for the YuE2 BF16 lm_head.
///
/// Each outer step processes 16 columns (= two 8-wide AVX2 vectors)
/// so the BF16→F32 promotion (`_mm256_cvtepu16_epi32` +
/// `_mm256_slli_epi32`) is amortized across 16 columns instead of
/// 8, lifting the per-block decode overhead out of the FMA hot path
/// on wider `width`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_4_avx2(input: &[f32], weight: &[u8], width: usize) -> [f32; 4] {
    use std::arch::x86_64::*;

    let mut accumulators = [_mm256_setzero_ps(); 4];
    let mut column = 0;
    while column + 16 <= width {
        let chunk0 = _mm_loadu_si128(weight.as_ptr().add(column * 2) as *const __m128i);
        let chunk1 = _mm_loadu_si128(weight.as_ptr().add((column + 8) * 2) as *const __m128i);
        let bits0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(chunk0), 16);
        let bits1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(chunk1), 16);
        let w0 = _mm256_castsi256_ps(bits0);
        let w1 = _mm256_castsi256_ps(bits1);
        for row in 0..4 {
            let base = row * width + column;
            accumulators[row] = _mm256_fmadd_ps(
                w0,
                _mm256_loadu_ps(input.as_ptr().add(base)),
                accumulators[row],
            );
            accumulators[row] = _mm256_fmadd_ps(
                w1,
                _mm256_loadu_ps(input.as_ptr().add(base + 8)),
                accumulators[row],
            );
        }
        column += 16;
    }
    while column + 8 <= width {
        let chunk = _mm_loadu_si128(weight.as_ptr().add(column * 2) as *const __m128i);
        let bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(chunk), 16);
        let w = _mm256_castsi256_ps(bits);
        for row in 0..4 {
            let base = row * width + column;
            accumulators[row] = _mm256_fmadd_ps(
                w,
                _mm256_loadu_ps(input.as_ptr().add(base)),
                accumulators[row],
            );
        }
        column += 8;
    }
    let mut sums = std::array::from_fn(|row| hsum_ps(accumulators[row]));
    while column < width {
        let bits = u16::from_le_bytes([weight[column * 2], weight[column * 2 + 1]]);
        let value = bf16_to_f32(bits);
        for row in 0..4 {
            sums[row] += value * input[row * width + column];
        }
        column += 1;
    }
    sums
}

#[inline]
fn dot_bf16_f32_scalar(a: &[f32], b: &[u8], n: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = 0;
    while i < n {
        let bits = u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
        sum += bf16_to_f32(bits) * a[i];
        i += 1;
    }
    sum
}

// Helper: horizontal sum of 4 lanes in a 128-bit __m128 (requires SSE3).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn _mm_hsum_ps_4(v: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    let shuf = _mm_movehdup_ps(v);
    let sums = _mm_add_ps(v, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_add_ps(sums, shuf2)
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    feature = "ggml-f16-dot-parity"
))]
use dot_f16_half_neon as dot_f16_neon;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
// The feature is enabled *here* rather than on the whole crate: `fmla .8h`
// needs LLVM's `fullfp16`, and a crate-wide `-C target-feature=+fp16` would
// also turn `is_aarch64_feature_detected!("fp16")` into a constant `true`,
// which is how the F16 paths ended up running on CPUs that have no
// half-precision arithmetic. Keeping it local leaves the crate buildable
// without any FP16 flag and leaves the runtime probe honest.
#[target_feature(enable = "fp16")]
unsafe fn dot_f16_half_neon(x: *const u16, y: *const u16, n: usize) -> f32 {
    debug_assert_eq!(n % 32, 0);
    let bits: u32;
    // `fmla v.8h`: four **f16** accumulators, widened to f32 only at the end.
    // Bit-for-bit what ggml's NEON attention dot does, and what
    // `neon_f16_attention_dot_matches_ggml_four_accumulator_reduction` pins.
    //
    // The generic dot keeps this opt-in because it is not free of accuracy:
    // the whole sum carries f16 precision, which costs about
    // `sqrt(head_dim) * eps_f16` and can overflow to inf past 65504. The x86
    // path never did this -- `_mm256_cvtph_ps` then `_mm256_fmadd_ps` -- so
    // leaving this on by default also made the same function mean two different
    // things depending on the host. TODO-025. `dot_f16_kv` is the one caller
    // that takes it unconditionally, and it retries in f32 when the half sum
    // is not finite.
    asm!(
        "movi v0.8h, #0", "movi v1.8h, #0",
        "movi v2.8h, #0", "movi v3.8h, #0",
        "cbz {n}, 2f",
        "1:",
        "ld1 {{v4.8h-v7.8h}}, [{x}], #64",
        "ld1 {{v16.8h-v19.8h}}, [{y}], #64",
        "fmla v0.8h, v4.8h, v16.8h",
        "fmla v1.8h, v5.8h, v17.8h",
        "fmla v2.8h, v6.8h, v18.8h",
        "fmla v3.8h, v7.8h, v19.8h",
        "subs {n}, {n}, #32",
        "b.ne 1b",
        "2:",
        "fadd v0.8h, v0.8h, v2.8h",
        "fadd v1.8h, v1.8h, v3.8h",
        "fadd v0.8h, v0.8h, v1.8h",
        "fcvtl v4.4s, v0.4h",
        "fcvtl2 v5.4s, v0.8h",
        "fadd v4.4s, v4.4s, v5.4s",
        "faddp v4.4s, v4.4s, v4.4s",
        "faddp s4, v4.2s",
        "fmov {bits:w}, s4",
        x = inout(reg) x => _,
        y = inout(reg) y => _,
        n = inout(reg) n => _,
        bits = lateout(reg) bits,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        options(nostack, readonly),
    );
    f32::from_bits(bits)
}

/// `FMLAL`: f16 operands, **f32** accumulator.
///
/// This is the instruction the operation actually wants. The operands stay f16,
/// so storage, load bandwidth and the decode cost are unchanged; only the
/// accumulator widens, which is what removes the ~`sqrt(n) * eps_f16` drift,
/// the 65504 overflow and the subnormal underflow that the `fmla .8h` form
/// carries. It matches what the x86 path has always done, so the same function
/// stops meaning two different things per architecture.
///
/// FMLAL requires FEAT_FHM; the shared dispatch checks it before entering here.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    not(feature = "ggml-f16-dot-parity")
))]
// The feature is enabled *here* rather than on the whole crate: `fmlal`
// needs LLVM's `fp16fml`, and a crate-wide `-C target-feature=+fhm` would
// also turn `is_aarch64_feature_detected!("fhm")` into a constant `true`.
// See `dot_f16_half_neon` and `ops::capability`.
#[target_feature(enable = "fhm")]
unsafe fn dot_f16_neon(x: *const u16, y: *const u16, n: usize) -> f32 {
    debug_assert_eq!(n % 32, 0);
    let bits: u32;
    // Loads are four halves at a time rather than eight: `fmlal` consumes a
    // `.4h` view, and A64 has no way to name the upper half of a register that
    // was loaded as `.8h`. Loading `.4h` keeps the lane mapping obvious and
    // costs one extra load instruction per 32 elements against a full-rate FMA.
    //
    // Four accumulators, same shape as the parity version, so the summation tree
    // is a tree rather than a chain.
    asm!(
        "movi v0.4s, #0", "movi v1.4s, #0",
        "movi v2.4s, #0", "movi v3.4s, #0",
        "cbz {n}, 2f",
        "1:",
        "ld1 {{v4.4h}}, [{x}], #8",
        "ld1 {{v16.4h}}, [{y}], #8",
        "fmlal v0.4s, v4.4h, v16.4h",
        "ld1 {{v5.4h}}, [{x}], #8",
        "ld1 {{v17.4h}}, [{y}], #8",
        "fmlal v1.4s, v5.4h, v17.4h",
        "ld1 {{v6.4h}}, [{x}], #8",
        "ld1 {{v18.4h}}, [{y}], #8",
        "fmlal v2.4s, v6.4h, v18.4h",
        "ld1 {{v7.4h}}, [{x}], #8",
        "ld1 {{v19.4h}}, [{y}], #8",
        "fmlal v3.4s, v7.4h, v19.4h",
        "ld1 {{v8.4h}}, [{x}], #8",
        "ld1 {{v20.4h}}, [{y}], #8",
        "fmlal v0.4s, v8.4h, v20.4h",
        "ld1 {{v9.4h}}, [{x}], #8",
        "ld1 {{v21.4h}}, [{y}], #8",
        "fmlal v1.4s, v9.4h, v21.4h",
        "ld1 {{v10.4h}}, [{x}], #8",
        "ld1 {{v22.4h}}, [{y}], #8",
        "fmlal v2.4s, v10.4h, v22.4h",
        "ld1 {{v11.4h}}, [{x}], #8",
        "ld1 {{v23.4h}}, [{y}], #8",
        "fmlal v3.4s, v11.4h, v23.4h",
        "subs {n}, {n}, #32",
        "b.ne 1b",
        "2:",
        "fadd v0.4s, v0.4s, v1.4s",
        "fadd v2.4s, v2.4s, v3.4s",
        "fadd v0.4s, v0.4s, v2.4s",
        "faddp v0.4s, v0.4s, v0.4s",
        "faddp s0, v0.2s",
        "fmov {bits:w}, s0",
        x = inout(reg) x => _,
        y = inout(reg) y => _,
        n = inout(reg) n => _,
        bits = lateout(reg) bits,
        out("v0") _, out("v1") _, out("v2") _, out("v3") _,
        out("v4") _, out("v5") _, out("v6") _, out("v7") _,
        out("v8") _, out("v9") _, out("v10") _, out("v11") _,
        out("v16") _, out("v17") _, out("v18") _, out("v19") _,
        out("v20") _, out("v21") _, out("v22") _, out("v23") _,
        options(nostack, readonly),
    );
    f32::from_bits(bits)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f16_f32_neon(a: &[f32], b: &[u16], n: usize) -> f32 {
    use std::arch::aarch64::*;
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        let halves = vreinterpret_f16_u16(vld1_u16(b.as_ptr().add(i)));
        acc = vfmaq_f32(acc, vld1q_f32(a.as_ptr().add(i)), vcvt_f32_f16(halves));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc);
    while i < n {
        sum += a[i] * f16_to_f32(b[i]);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
unsafe fn dot_f16_f32_avx2(a: &[f32], b_f16: &[u16], n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let hb = _mm_loadu_si128(b_f16.as_ptr().add(i) as *const __m128i);
        let vb = _mm256_cvtph_ps(hb);
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = hsum_ps(acc);
    while i < n {
        sum += a[i] * f16_to_f32(b_f16[i]);
        i += 1;
    }
    sum
}

pub fn vec_mad_f16_f32(y: &mut [f32], x_f16: &[u16], v: f32) {
    debug_assert_eq!(y.len(), x_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && has_f16c() {
            unsafe {
                vec_mad_f16_f32_avx2(y, x_f16, v);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                vec_mad_f16_f32_neon(y, x_f16, v);
            }
            return;
        }
    }
    for i in 0..y.len() {
        y[i] += v * f16_to_f32(x_f16[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_mad_f16_f32_neon(y: &mut [f32], x: &[u16], scale: f32) {
    use std::arch::aarch64::*;
    let scale_v = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= y.len() {
        let halves = vreinterpret_f16_u16(vld1_u16(x.as_ptr().add(i)));
        let result = vfmaq_f32(vld1q_f32(y.as_ptr().add(i)), vcvt_f32_f16(halves), scale_v);
        vst1q_f32(y.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < y.len() {
        y[i] += scale * f16_to_f32(x[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
unsafe fn vec_mad_f16_f32_avx2(y: &mut [f32], x_f16: &[u16], v: f32) {
    use std::arch::x86_64::*;
    let vv = _mm256_set1_ps(v);
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        let hx = _mm_loadu_si128(x_f16.as_ptr().add(i) as *const __m128i);
        let xf = _mm256_cvtph_ps(hx);
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(vv, xf, yi));
        i += 8;
    }
    if i + 4 <= n {
        let vv128 = _mm256_castps256_ps128(vv);
        let yi = _mm_loadu_ps(y.as_ptr().add(i));
        let hx = _mm_loadl_epi64(x_f16.as_ptr().add(i) as *const __m128i);
        let xf = _mm_cvtph_ps(hx);
        _mm_storeu_ps(y.as_mut_ptr().add(i), _mm_fmadd_ps(vv128, xf, yi));
        i += 4;
    }
    while i < n {
        y[i] += v * f16_to_f32(x_f16[i]);
        i += 1;
    }
}

/// F32 products accumulated in F64, matching the GGML scalar attention contract.
#[inline(always)]
pub fn dot_f32_f64_acc(a: &[f32], b: &[f32], n: usize) -> f32 {
    a[..n]
        .iter()
        .zip(&b[..n])
        .map(|(&x, &y)| f64::from(x * y))
        .sum::<f64>() as f32
}

#[test]
fn f64_accumulation_retains_cancellation_residual() {
    assert_eq!(dot_f32_f64_acc(&[1e8, 1.0, -1e8], &[1.0; 3], 3), 1.0);
    assert_eq!(dot_f32_f64_acc(&[], &[], 0), 0.0);
}

#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32], n: usize) -> f32 {
    if crate::ops::scalar_mode() {
        // ggml's scalar F32 dot rounds products to F32 and accumulates in F64.
        return dot_f32_f64_acc(a, b, n);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { dot_f32_avx2(a, b, n) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { dot_f32_neon(a, b, n) };
        }
    }
    dot_f32_scalar(a, b, n)
}

/// Four F32 dot products against one shared vector:
/// `out[i] = dot(q[i], k)` for four contiguous `n`-element queries.
///
/// Each kernel keeps the same per-query accumulation order as [`dot_f32`],
/// so every result is bit-identical to calling `dot_f32` four times; the
/// only saving is that `k` is loaded once per block. Dispatch stays inside
/// the shared op so model code does not check the host ISA.
pub fn dot_f32_4_queries(q: &[f32], k: &[f32], n: usize) -> [f32; 4] {
    assert!(q.len() >= 4 * n && k.len() >= n);
    if crate::ops::scalar_mode() {
        return std::array::from_fn(|row| dot_f32(&q[row * n..(row + 1) * n], k, n));
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_f32_4_queries_avx2(q, k, n) };
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        return unsafe { dot_f32_4_queries_neon(q, k, n) };
    }
    std::array::from_fn(|row| dot_f32(&q[row * n..(row + 1) * n], k, n))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_4_queries_avx2(q: &[f32], k: &[f32], n: usize) -> [f32; 4] {
    use std::arch::x86_64::*;

    let q0 = q.as_ptr();
    let q1 = q0.add(n);
    let q2 = q1.add(n);
    let q3 = q2.add(n);
    let kp = k.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let kv = _mm256_loadu_ps(kp.add(i));
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.add(i)), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.add(i)), kv, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.add(i)), kv, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.add(i)), kv, a3);
        i += 8;
    }
    let mut out = [hsum_ps(a0), hsum_ps(a1), hsum_ps(a2), hsum_ps(a3)];
    while i < n {
        let kv = *kp.add(i);
        out[0] += *q0.add(i) * kv;
        out[1] += *q1.add(i) * kv;
        out[2] += *q2.add(i) * kv;
        out[3] += *q3.add(i) * kv;
        i += 1;
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_f32_4_queries_neon(q: &[f32], k: &[f32], n: usize) -> [f32; 4] {
    use std::arch::aarch64::*;

    let q0 = q.as_ptr();
    let q1 = q0.add(n);
    let q2 = q1.add(n);
    let q3 = q2.add(n);
    let kp = k.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let mut a00 = zero;
    let mut a01 = zero;
    let mut a02 = zero;
    let mut a03 = zero;
    let mut a10 = zero;
    let mut a11 = zero;
    let mut a12 = zero;
    let mut a13 = zero;
    let mut a20 = zero;
    let mut a21 = zero;
    let mut a22 = zero;
    let mut a23 = zero;
    let mut a30 = zero;
    let mut a31 = zero;
    let mut a32 = zero;
    let mut a33 = zero;
    let mut i = 0;
    while i + 16 <= n {
        let k0 = vld1q_f32(kp.add(i));
        let k1 = vld1q_f32(kp.add(i + 4));
        let k2 = vld1q_f32(kp.add(i + 8));
        let k3 = vld1q_f32(kp.add(i + 12));

        a00 = vfmaq_f32(a00, vld1q_f32(q0.add(i)), k0);
        a01 = vfmaq_f32(a01, vld1q_f32(q0.add(i + 4)), k1);
        a02 = vfmaq_f32(a02, vld1q_f32(q0.add(i + 8)), k2);
        a03 = vfmaq_f32(a03, vld1q_f32(q0.add(i + 12)), k3);
        a10 = vfmaq_f32(a10, vld1q_f32(q1.add(i)), k0);
        a11 = vfmaq_f32(a11, vld1q_f32(q1.add(i + 4)), k1);
        a12 = vfmaq_f32(a12, vld1q_f32(q1.add(i + 8)), k2);
        a13 = vfmaq_f32(a13, vld1q_f32(q1.add(i + 12)), k3);
        a20 = vfmaq_f32(a20, vld1q_f32(q2.add(i)), k0);
        a21 = vfmaq_f32(a21, vld1q_f32(q2.add(i + 4)), k1);
        a22 = vfmaq_f32(a22, vld1q_f32(q2.add(i + 8)), k2);
        a23 = vfmaq_f32(a23, vld1q_f32(q2.add(i + 12)), k3);
        a30 = vfmaq_f32(a30, vld1q_f32(q3.add(i)), k0);
        a31 = vfmaq_f32(a31, vld1q_f32(q3.add(i + 4)), k1);
        a32 = vfmaq_f32(a32, vld1q_f32(q3.add(i + 8)), k2);
        a33 = vfmaq_f32(a33, vld1q_f32(q3.add(i + 12)), k3);
        i += 16;
    }
    let mut out = [
        vaddvq_f32(vaddq_f32(vaddq_f32(a00, a02), vaddq_f32(a01, a03))),
        vaddvq_f32(vaddq_f32(vaddq_f32(a10, a12), vaddq_f32(a11, a13))),
        vaddvq_f32(vaddq_f32(vaddq_f32(a20, a22), vaddq_f32(a21, a23))),
        vaddvq_f32(vaddq_f32(vaddq_f32(a30, a32), vaddq_f32(a31, a33))),
    ];
    while i < n {
        let kv = *kp.add(i);
        out[0] += *q0.add(i) * kv;
        out[1] += *q1.add(i) * kv;
        out[2] += *q2.add(i) * kv;
        out[3] += *q3.add(i) * kv;
        i += 1;
    }
    out
}

/// The F32 dot in **one** reduction order, for the paths a device has to
/// reproduce bit for bit.
///
/// `dot_f32` picks its order from the machine it runs on: the x86 AVX2
/// kernel's eight-lane FMA tree, the aarch64 NEON kernel's four
/// accumulators, a scalar fallback, or ggml's f64 accumulator.  The Qwen3-ASR
/// audio tower needs the device's attention to reproduce the host's dot
/// **bit for bit**, and the attention's score and value reductions are the
/// two places where the order shows up (COMPLETED_NOTES §1.15), so the tower uses this
/// order instead.
///
/// It is the x86 AVX2 tree, written out: eight lanes, each accumulating
/// every eighth element with one fused multiply-add, then the horizontal
/// sum `((L0+L4)+(L1+L5)) + ((L2+L6)+(L3+L7))`, then the elements past the
/// last full vector, one at a time, added to that sum.  On an x86 host with
/// AVX2 and FMA this is bit for bit what `dot_f32` computes; on every other
/// host it is the same bits as well, which is the point -- the order no
/// longer depends on the machine.
pub fn dot_f32_reference_order(a: &[f32], b: &[f32], n: usize) -> f32 {
    let (a, b) = (&a[..n], &b[..n]);
    let mut lanes = [0.0f32; 8];
    let mut index = 0;
    while index + 8 <= n {
        for lane in 0..8 {
            lanes[lane] = a[index + lane].mul_add(b[index + lane], lanes[lane]);
        }
        index += 8;
    }
    let mut sum = (lanes[0] + lanes[4]) + (lanes[1] + lanes[5]);
    sum += (lanes[2] + lanes[6]) + (lanes[3] + lanes[7]);
    while index < n {
        sum += a[index] * b[index];
        index += 1;
    }
    sum
}

#[inline(always)]
pub fn vec_scale_f32(y: &mut [f32], v: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                vec_scale_f32_avx2(y, v);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                vec_scale_f32_neon(y, v);
            }
            return;
        }
    }
    for y_i in y.iter_mut() {
        *y_i *= v;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_scale_f32_neon(y: &mut [f32], scale: f32) {
    use std::arch::aarch64::*;
    let scale_v = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= y.len() {
        vst1q_f32(
            y.as_mut_ptr().add(i),
            vmulq_f32(vld1q_f32(y.as_ptr().add(i)), scale_v),
        );
        i += 4;
    }
    while i < y.len() {
        y[i] *= scale;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn vec_scale_f32_avx2(y: &mut [f32], v: f32) {
    use std::arch::x86_64::*;
    let vv = _mm256_set1_ps(v);
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_mul_ps(yi, vv));
        i += 8;
    }
    if i + 4 <= n {
        let vv128 = _mm256_castps256_ps128(vv);
        let yi = _mm_loadu_ps(y.as_ptr().add(i));
        _mm_storeu_ps(y.as_mut_ptr().add(i), _mm_mul_ps(yi, vv128));
        i += 4;
    }
    while i < n {
        y[i] *= v;
        i += 1;
    }
}

// Horizontal sum of an __m256 (8x f32 lanes).
//
// TODO(minicpm): the current reduction order is `_mm_add_ps(v_hi, v_lo) ->
// _mm_add_ps(_, movehl) -> _mm_add_ss(_, movehdup)`. For MiniCPM-Small (Q8_0
// matmul kernels) the same total is reproduced bit-exactly by:
//   res = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
//   res = _mm_add_ps(res, _mm_movehl_ps(res, res));
//   res = _mm_add_ss(res, _mm_movehdup_ps(res));
//   _mm_cvtss_f32(res)
// which matches llama.cpp's `hsum_float_8` (the same pattern, no extra
// rounds).  If a future model needs a different rounding mode, e.g. Kahan
// pairwise summation, add it here behind a config flag and keep the current
// fast path as the default.
#[inline(always)]
#[cfg(target_arch = "x86_64")]
pub unsafe fn hsum_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(hi, lo);
    let shuf = _mm_movehdup_ps(s128);
    let s2 = _mm_add_ps(s128, shuf);
    let s3 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, s3))
}
pub fn vec_mad_f32(y: &mut [f32], x: &[f32], v: f32) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                vec_mad_f32_avx2(y, x, v);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                vec_mad_f32_neon(y, x, v);
            }
            return;
        }
    }
    let vv = v;
    for i in 0..y.len() {
        y[i] += vv * x[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_mad_f32_neon(y: &mut [f32], x: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let scale_v = vdupq_n_f32(scale);
    let mut i = 0;
    while i + 4 <= y.len() {
        let result = vfmaq_f32(
            vld1q_f32(y.as_ptr().add(i)),
            vld1q_f32(x.as_ptr().add(i)),
            scale_v,
        );
        vst1q_f32(y.as_mut_ptr().add(i), result);
        i += 4;
    }
    while i < y.len() {
        y[i] += x[i] * scale;
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn vec_mad_f32_avx2(y: &mut [f32], x: &[f32], v: f32) {
    use std::arch::x86_64::*;
    let vv = _mm256_set1_ps(v);
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        let xi = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(vv, xi, yi));
        i += 8;
    }
    if i + 4 <= n {
        let vv128 = _mm256_castps256_ps128(vv);
        let yi = _mm_loadu_ps(y.as_ptr().add(i));
        let xi = _mm_loadu_ps(x.as_ptr().add(i));
        _mm_storeu_ps(y.as_mut_ptr().add(i), _mm_fmadd_ps(vv128, xi, yi));
        i += 4;
    }
    while i < n {
        y[i] += v * x[i];
        i += 1;
    }
}

/// y[i] = y[i] + y[i] * x[i]  (fused self-mul-add).
///
/// 算子语义：`y += y * x`。两个操作数都是向量（y 既是累加器又是被乘数）。
/// AVX2/FMA 走 `_mm256_fmadd_ps(y, x, y)`：累加器先读后写，FMA 硬件语义保证正确。
/// NEON 走 `vfmaq_f32(y, y, x)`。
/// 不走 `vec_mad_f32(y, x, v)`，因为 `v` 只能是标量 broadcast，无法表达向量被乘数。
pub fn vec_mad_self_f32(y: &mut [f32], x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe {
                vec_mad_self_f32_avx2(y, x);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                vec_mad_self_f32_neon(y, x);
            }
            return;
        }
    }
    for i in 0..y.len() {
        y[i] += y[i] * x[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_mad_self_f32_avx2(y: &mut [f32], x: &[f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        let xi = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(yi, xi, yi));
        i += 8;
    }
    if i + 4 <= n {
        let yi = _mm_loadu_ps(y.as_ptr().add(i));
        let xi = _mm_loadu_ps(x.as_ptr().add(i));
        _mm_storeu_ps(y.as_mut_ptr().add(i), _mm_fmadd_ps(yi, xi, yi));
        i += 4;
    }
    while i < n {
        y[i] += y[i] * x[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_mad_self_f32_neon(y: &mut [f32], x: &[f32]) {
    use std::arch::aarch64::*;
    let mut i = 0;
    while i + 4 <= y.len() {
        let yi = vld1q_f32(y.as_ptr().add(i));
        let xi = vld1q_f32(x.as_ptr().add(i));
        vst1q_f32(y.as_mut_ptr().add(i), vfmaq_f32(yi, yi, xi));
        i += 4;
    }
    while i < y.len() {
        y[i] += y[i] * x[i];
        i += 1;
    }
}

/// `y[i] += x[i] * scale[i]` with a per-element scale vector.
///
/// VibeVoice ASR encoder (ConvNeXt-style blocks) does a per-channel
/// `x[token * dim + channel] += conv_out * gamma[channel]` loop for
/// every mixer and FFN branch; with token counts in the low hundreds
/// and channels in the 32-512 range the loop runs many times per
/// streaming chunk.  The AVX2/NEON kernels collapse it into a single
/// FMA per lane group and free the scalar fallback for unit tests.
pub fn vec_mad_per_channel_f32(y: &mut [f32], x: &[f32], scale: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    debug_assert!(scale.len() >= x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe { vec_mad_per_channel_f32_avx2(y, x, scale) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe { vec_mad_per_channel_f32_neon(y, x, scale) };
            return;
        }
    }
    for i in 0..y.len() {
        y[i] += x[i] * scale[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_mad_per_channel_f32_avx2(y: &mut [f32], x: &[f32], scale: &[f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        let xi = _mm256_loadu_ps(x.as_ptr().add(i));
        let si = _mm256_loadu_ps(scale.as_ptr().add(i));
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(xi, si, yi));
        i += 8;
    }
    if i + 4 <= n {
        let yi = _mm_loadu_ps(y.as_ptr().add(i));
        let xi = _mm_loadu_ps(x.as_ptr().add(i));
        let si = _mm_loadu_ps(scale.as_ptr().add(i));
        _mm_storeu_ps(y.as_mut_ptr().add(i), _mm_fmadd_ps(xi, si, yi));
        i += 4;
    }
    while i < n {
        y[i] += x[i] * scale[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_mad_per_channel_f32_neon(y: &mut [f32], x: &[f32], scale: &[f32]) {
    use std::arch::aarch64::*;
    let mut i = 0;
    while i + 4 <= y.len() {
        let yi = vld1q_f32(y.as_ptr().add(i));
        let xi = vld1q_f32(x.as_ptr().add(i));
        let si = vld1q_f32(scale.as_ptr().add(i));
        vst1q_f32(y.as_mut_ptr().add(i), vfmaq_f32(yi, xi, si));
        i += 4;
    }
    while i < y.len() {
        y[i] += x[i] * scale[i];
        i += 1;
    }
}

/// `y[i] += x[i] * scale[i % scale_len]` — broadcast a short per-channel
/// `scale` vector across the longer `x`/`y` pair.  Used by the VibeVoice
/// ASR encoder to fuse its mixer/FFN `x[token*dim + c] += value * gamma[c]`
/// pattern into a single SIMD FMA loop without re-staging `gamma`.
pub fn vec_mad_per_channel_f32_broadcast(y: &mut [f32], x: &[f32], scale: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    let period = scale.len();
    assert!(period > 0, "vec_mad_per_channel_f32_broadcast: empty scale");
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            unsafe { vec_mad_per_channel_f32_broadcast_avx2(y, x, scale, period) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            unsafe {
                vec_mad_per_channel_f32_broadcast_neon(y, x, scale, period);
            }
            return;
        }
    }
    for i in 0..y.len() {
        y[i] += x[i] * scale[i % period];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn vec_mad_per_channel_f32_broadcast_avx2(
    y: &mut [f32],
    x: &[f32],
    scale: &[f32],
    period: usize,
) {
    use std::arch::x86_64::*;
    assert!(
        period % 8 == 0,
        "vec_mad_per_channel_f32_broadcast: period {period} must be a multiple of 8"
    );
    let n = y.len();
    let mut i = 0;
    while i + 8 <= n {
        // Pin c0 to an 8-aligned boundary so the 8-lane broadcast load
        // reads exactly one chunk of the per-channel scale vector.
        // Callers (VibeVoice encoder) always pass `period` divisible by 8
        // (the channel count is a multiple of 32) and y.len() a multiple
        // of `period`, so the (i % period == 0) invariant holds on the
        // SIMD path and we never cross a scale boundary mid-vector.
        let c0 = i % period;
        let sc = _mm256_loadu_ps(scale.as_ptr().add(c0));
        let yi = _mm256_loadu_ps(y.as_ptr().add(i));
        let xi = _mm256_loadu_ps(x.as_ptr().add(i));
        _mm256_storeu_ps(y.as_mut_ptr().add(i), _mm256_fmadd_ps(xi, sc, yi));
        i += 8;
    }
    while i < n {
        y[i] += x[i] * scale[i % period];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vec_mad_per_channel_f32_broadcast_neon(
    y: &mut [f32],
    x: &[f32],
    scale: &[f32],
    period: usize,
) {
    use std::arch::aarch64::*;
    assert!(
        period % 4 == 0,
        "vec_mad_per_channel_f32_broadcast: period {period} must be a multiple of 4"
    );
    let mut i = 0;
    while i + 4 <= y.len() {
        let c0 = i % period;
        let sc = vld1q_f32(scale.as_ptr().add(c0));
        let yi = vld1q_f32(y.as_ptr().add(i));
        let xi = vld1q_f32(x.as_ptr().add(i));
        vst1q_f32(y.as_mut_ptr().add(i), vfmaq_f32(yi, xi, sc));
        i += 4;
    }
    while i < y.len() {
        y[i] += x[i] * scale[i % period];
        i += 1;
    }
}

/// `sum_f32(values) = Σ values[i]`，返回 f64 保证累加精度。
/// 通用 reduce op：与 `sum_sq_f32` 配对，`qwen35/vision.rs` 用它构造
/// `Σ(x - mean)² = sum_sq - 2·mean·sum + n·mean²`。
/// 实测：AVX2 上 ~4-5× 标量 f64 reduce。
pub fn sum_f32(values: &[f32]) -> f64 {
    let _n = values.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { sum_f32_avx2(values) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { sum_f32_neon(values) };
        }
    }
    let mut acc = 0.0f64;
    for &value in values {
        acc += f64::from(value);
    }
    acc
}

/// `sum_sq_centered_f32(x, mean) = Σ (xᵢ - mean)²`，返回 f64。
///
/// **为什么有这个函数**：直接做 `(xᵢ - mean)²` per-element（每元素 bounded 误差）
/// 然后求和，比代数恒等式 `Σx² - n·mean²` **无条件数值稳定**——后者在
/// `mean² >> Var` 时会有灾难性 cancellation（位损失随 `mean²/Var` 放大）。
///
/// 实测对比（`mean=1000, Var=1`, n=576）：
/// - 代数恒等式：f64 位损失 ~20 bit（worst case 可放大 1e6 倍）
/// - per-element：f64 位损失 ≤3 bit，与 `mean/Var` 大小无关
///
/// AVX2 实测：~4-5× 标量 f64 reduce（单 pass：broadcast mean → sub → square → 累加到 f64）。
pub fn sum_sq_centered_f32(values: &[f32], mean: f32) -> f64 {
    let _n = values.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { sum_sq_centered_f32_avx2(values, mean) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { sum_sq_centered_f32_neon(values, mean) };
        }
    }
    let mut acc = 0.0f64;
    for &value in values {
        let d = value - mean;
        acc += f64::from(d * d);
    }
    acc
}

/// `sum_sq_centered_f32(x, mean) = Σ (xᵢ - mean)²` with llama.cpp's own
/// reduction order.
///
/// llama.cpp reduces the LayerNorm variance in `ggml_vec_cvar_f32`: the
/// squared deviations are summed in **f32** inside the vector unit and only
/// the per-group result reaches the f64 accumulator. `sum_sq_centered_f32`
/// instead promotes every square to f64, which is more accurate but lands one
/// rounding away from the reference.
///
/// **This is not the default, and the audio tower does not use it.** The
/// Jina v5 Omni audio tower's declared reference is `llama.cpp @ b96806d`
/// (`docs/MODEL_LIST.md`), and aligning the tower to it bit for bit is
/// possible — this function is one of the five operators that takes it
/// there. It is also **not worth it**: the aligned tower's projection differs
/// from the reference by a relative L2 of 1.6e-3 with a cosine of 0.9999987,
/// which is behaviourally indistinguishable, and the alignment costs a
/// fused multiply-add in the mel FFT (0.0007% of the tower) plus a less
/// accurate variance reduction. So the tower keeps the repository's own
/// arithmetic and `docs/develop/GGML_PARITY_BOUNDARY.md` has the whole bill.
///
/// This function stays as the **opt-in entry point** for anyone who needs
/// llama.cpp's exact reduction — a parity harness or a diagnostic that
/// bisects the tower against llama.cpp layer by layer — which is the one
/// use of a ggml path the document always supported.
///
/// Reference: `ggml/src/ggml-cpu/vec.cpp` `ggml_vec_cvar_f32`.
pub fn sum_sq_centered_f32_ggml(values: &[f32], mean: f32) -> f64 {
    let _n = values.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { sum_sq_centered_f32_ggml_avx2(values, mean) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { sum_sq_centered_f32_ggml_neon(values, mean) };
        }
    }
    let mut acc = 0.0f64;
    for &value in values {
        let d = value - mean;
        acc += f64::from(d * d);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_sq_centered_f32_ggml_avx2(values: &[f32], mean: f32) -> f64 {
    use std::arch::x86_64::*;
    let n = values.len();
    let vmean = _mm256_set1_ps(mean);
    let mut acc = 0.0f64;
    let mut i = 0;
    // llama.cpp's AVX2 group: eight squares reduced pairwise in f32.
    while i + 8 <= n {
        let v = _mm256_loadu_ps(values.as_ptr().add(i));
        let d = _mm256_sub_ps(v, vmean);
        let sq = _mm256_mul_ps(d, d);
        let mut lanes = _mm_add_ps(_mm256_extractf128_ps(sq, 1), _mm256_castps256_ps128(sq));
        lanes = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
        lanes = _mm_add_ss(lanes, _mm_movehdup_ps(lanes));
        acc += f64::from(_mm_cvtss_f32(lanes));
        i += 8;
    }
    while i < n {
        let d = values[i] - mean;
        acc += f64::from(d * d);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_sq_centered_f32_ggml_neon(values: &[f32], mean: f32) -> f64 {
    use std::arch::aarch64::*;
    let n = values.len();
    let vmean = vdupq_n_f32(mean);
    let mut acc = 0.0f64;
    let mut i = 0;
    // llama.cpp's NEON group: four squares reduced in f32.
    while i + 4 <= n {
        let v = vld1q_f32(values.as_ptr().add(i));
        let d = vsubq_f32(v, vmean);
        let sq = vmulq_f32(d, d);
        acc += f64::from(vaddvq_f32(sq));
        i += 4;
    }
    while i < n {
        let d = values[i] - mean;
        acc += f64::from(d * d);
        i += 1;
    }
    acc
}

/// `sum_sq_f32(values) = Σ values[i]²`，返回 f64 保证 reduce 精度。
/// 通用 reduce op：被 `rms_norm` / `rms_norm_inplace` 用于 mean_sq = sum_sq / n，
/// 也可被 layer norm、variance computation、L2 norm 等复用。
/// 实测：AVX2 上 ~4-5× 标量 f64 reduce（@1024 denoise 节省 ~20s）。
/// 精度策略：不在 f32 lane 内 partial sum（hsum_ps 会引入 ~3 ULP 误差 → PNG 不一致）；
/// 每个 f32 square 立即 promote 到 f64 后按**唯一一种**顺序累加。
///
/// **归约顺序是跨架构契约**：所有实现（AVX2 / NEON / 标量 fallback）都用
/// `sum_sq_f32_reference_order` 描述的同一顺序 —— 每 8 元组一棵树
/// `((s0+s2)+(s1+s3)) + ((s4+s6)+(s5+s7))`，组贡献按顺序累进单一 f64
/// 累加器，尾部（n mod 8）单独累加后 `acc + tail`。
///
/// GPU 的 `shaders/glsl/rms_norm.comp` 转录的正是这个顺序，因此 CPU 参考与
/// GPU 的 `mean_sq` 是**同一个 f64**，normed 输出逐位一致 —— 这正是
/// TODO-036 修掉 Qwen3-4B Q8_0 合同失败的前提。顺序若在某个架构上不同，
/// 两边的 f64 和会差 1-3 ULP（实测 aarch64 上宽度 2560 有 15% 的行不同），
/// 绝大多数情况被 `mean_sq` 的 f32 舍入吸收，但那是概率而不是保证；
/// 统一顺序把「统计上成立」变成「结构上成立」。
pub fn sum_sq_f32(values: &[f32]) -> f64 {
    let _n = values.len();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { sum_sq_f32_avx2(values) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon() {
            return unsafe { sum_sq_f32_neon(values) };
        }
    }
    sum_sq_f32_reference_order(values)
}

/// `sum_sq_f32` 的**唯一归约顺序**（跨架构契约）。
///
/// 每 8 个元素一组，组内按 `((s0+s2)+(s1+s3)) + ((s4+s6)+(s5+s7))` 求树，
/// 组贡献按出现顺序累进单一 f64 累加器；尾部（`n % 8` 个）单独累加，
/// 最后 `acc + tail`。`shaders/glsl/rms_norm.comp` 的 lane 0 串行归约、
/// `sum_sq_f32_avx2` 与 `sum_sq_f32_neon` 都与它逐位相同。
///
/// 同时作为**标量 fallback** 与回归测试的参考实现。
pub fn sum_sq_f32_reference_order(values: &[f32]) -> f64 {
    let n = values.len();
    let n8 = n / 8 * 8;
    let mut acc = 0.0f64;
    let mut i = 0;
    while i + 8 <= n8 {
        let mut s = [0.0f64; 8];
        for (slot, value) in s.iter_mut().zip(&values[i..i + 8]) {
            *slot = f64::from(value * value);
        }
        let lo = (s[0] + s[2]) + (s[1] + s[3]);
        let hi = (s[4] + s[6]) + (s[5] + s[7]);
        acc += lo + hi;
        i += 8;
    }
    let mut tail = 0.0f64;
    while i < n {
        let v = values[i];
        tail += f64::from(v * v);
        i += 1;
    }
    acc + tail
}

/// `__m256d` (4 f64) 横向归约到 1 个 f64。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_pd_256(v: std::arch::x86_64::__m256d) -> f64 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_pd(v, 1);
    let lo = _mm256_castpd256_pd128(v);
    let sum2 = _mm_add_pd(lo, hi);
    let shuf = _mm_shuffle_pd(sum2, sum2, 0x1);
    let sum1 = _mm_add_sd(sum2, shuf);
    _mm_cvtsd_f64(sum1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn widen_f32x4_to_f64_pairs(
    values: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float64x2_t,
    std::arch::aarch64::float64x2_t,
) {
    use std::arch::aarch64::*;
    (
        vcvt_f64_f32(vget_low_f32(values)),
        vcvt_f64_f32(vget_high_f32(values)),
    )
}

/// AVX2 reduce：`sum_sq = Σ values[i]²` as f64（bit-exact 与标量参考一致）。
/// 流程：每 8 元素做 `x*x`（f32 lane 内），立即 `_mm256_cvtps_pd` promote
/// 到 4 f64 doubles（low + high half），再 hsum 到 1 f64 加到 accumulator。
/// @1024 denoise 比标量 ~4-5× 加速。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_sq_f32_avx2(values: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = values.len();
    let n8 = n / 8 * 8;
    let mut acc = 0.0f64;
    let mut i = 0;
    while i + 8 <= n8 {
        let v = _mm256_loadu_ps(values.as_ptr().add(i));
        let sq = _mm256_mul_ps(v, v);
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(sq));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(sq, 1));
        acc += hsum_pd_256(lo) + hsum_pd_256(hi);
        i += 8;
    }
    let mut tail = 0.0f64;
    while i < n {
        let v = values[i];
        tail += f64::from(v * v);
        i += 1;
    }
    acc + tail
}

/// NEON reduce：`sum_sq = Σ values[i]²` as f64。
///
/// 顺序与 `sum_sq_f32_reference_order`（= `sum_sq_f32_avx2` = `rms_norm.comp`
/// 的 lane 0 串行归约）**逐位相同**：每 8 元组一棵树
/// `((s0+s2)+(s1+s3)) + ((s4+s6)+(s5+s7))`，组贡献按出现顺序累进单一 f64
/// 累加器，尾部（`n % 8` 个）单独累加后 `acc + tail`。
///
/// 旧实现是「16 元素批 → 8 条 f64 lane 累加 → 末尾横向归约」，与上面那个
/// 顺序**不同**：实测宽度 2560 时 15% 的行差 1-3 ULP，于是 aarch64 的 CPU
/// 参考和 GPU shader 成了两个求和。统一顺序后两个架构走同一条路径。
///
/// NEON 落地：f32 square 后立即 widen 到 f64（f32 → f64 精确），
/// `[s0,s1] + [s2,s3]` 一条 `vaddq_f64`，再把两个 lane 相加（单次舍入，
/// 与 shader 的 `lo = (s0+s2)+(s1+s3)` 同序）得 `(s0+s2)+(s1+s3)`；
/// 另一半同理。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_sq_f32_neon(values: &[f32]) -> f64 {
    use std::arch::aarch64::*;
    let n = values.len();
    let n8 = n / 8 * 8;
    let mut acc = 0.0f64;
    let mut i = 0;
    while i + 8 <= n8 {
        let low_half = vld1q_f32(values.as_ptr().add(i));
        let high_half = vld1q_f32(values.as_ptr().add(i + 4));
        let (low_low, low_high) = widen_f32x4_to_f64_pairs(vmulq_f32(low_half, low_half));
        let (high_low, high_high) = widen_f32x4_to_f64_pairs(vmulq_f32(high_half, high_half));
        // low_low = [s0,s1]，low_high = [s2,s3] → 相加得 [s0+s2, s1+s3]
        let pair_low = vaddq_f64(low_low, low_high);
        let pair_high = vaddq_f64(high_low, high_high);
        let lo = vgetq_lane_f64(pair_low, 0) + vgetq_lane_f64(pair_low, 1);
        let hi = vgetq_lane_f64(pair_high, 0) + vgetq_lane_f64(pair_high, 1);
        acc += lo + hi;
        i += 8;
    }
    let mut tail = 0.0f64;
    while i < n {
        let v = values[i];
        tail += f64::from(v * v);
        i += 1;
    }
    acc + tail
}

/// AVX2 reduce：`sum = Σ values[i]` as f64。
/// 流程：每 8 元素 promote 到 4 f64 doubles（low + high half），
/// 再 hsum 到 1 f64 加到 accumulator。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_f32_avx2(values: &[f32]) -> f64 {
    use std::arch::x86_64::*;
    let n = values.len();
    let n8 = n / 8 * 8;
    let mut acc = 0.0f64;
    let mut i = 0;
    while i + 8 <= n8 {
        let v = _mm256_loadu_ps(values.as_ptr().add(i));
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        acc += hsum_pd_256(lo) + hsum_pd_256(hi);
        i += 8;
    }
    let _tail = 0.0f64;
    while i < n {
        acc += f64::from(values[i]);
        i += 1;
    }
    acc
}

/// NEON reduce：`sum = Σ values[i]` as f64。
/// 流程：每 4 元素 promote 到 f64（2 个 f64 per 4 f32），对子对求和，
/// 再 `vaddq_f64` 累加到 `__m128d` accumulator，末尾 `vaddvq_f64` 归约。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_f32_neon(values: &[f32]) -> f64 {
    use std::arch::aarch64::*;
    let n = values.len();
    let n4 = n / 4 * 4;
    let mut acc_low = vdupq_n_f64(0.0);
    let mut acc_high = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 16 <= n4 {
        let v0 = vld1q_f32(values.as_ptr().add(i));
        let v1 = vld1q_f32(values.as_ptr().add(i + 4));
        let v2 = vld1q_f32(values.as_ptr().add(i + 8));
        let v3 = vld1q_f32(values.as_ptr().add(i + 12));
        let (s0_low, s0_high) = widen_f32x4_to_f64_pairs(v0);
        let (s1_low, s1_high) = widen_f32x4_to_f64_pairs(v1);
        let (s2_low, s2_high) = widen_f32x4_to_f64_pairs(v2);
        let (s3_low, s3_high) = widen_f32x4_to_f64_pairs(v3);
        acc_low = vaddq_f64(acc_low, vaddq_f64(s0_low, s1_low));
        acc_high = vaddq_f64(acc_high, vaddq_f64(s0_high, s1_high));
        acc_low = vaddq_f64(acc_low, vaddq_f64(s2_low, s3_low));
        acc_high = vaddq_f64(acc_high, vaddq_f64(s2_high, s3_high));
        i += 16;
    }
    let mut scalar_acc = vaddvq_f64(vaddq_f64(acc_low, acc_high));
    while i + 4 <= n4 {
        let v = vld1q_f32(values.as_ptr().add(i));
        let (low, high) = widen_f32x4_to_f64_pairs(v);
        scalar_acc += vaddvq_f64(low) + vaddvq_f64(high);
        i += 4;
    }
    let mut tail = 0.0f64;
    while i < n {
        scalar_acc += f64::from(values[i]);
        i += 1;
    }
    scalar_acc
}

/// AVX2 reduce：`sum_sq_centered = Σ (xᵢ - mean)²` as f64（bit-exact）。
/// 流程：每 8 元素 broadcast mean，`_mm256_sub_ps` 减，`_mm256_mul_ps` 平方，
/// 立即 `_mm256_cvtps_pd` promote 到 4 f64 doubles（low + high half），
/// hsum 到 1 f64 加到 accumulator。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn sum_sq_centered_f32_avx2(values: &[f32], mean: f32) -> f64 {
    use std::arch::x86_64::*;
    let n = values.len();
    let n8 = n / 8 * 8;
    let vmean = _mm256_set1_ps(mean);
    let mut acc = 0.0f64;
    let mut i = 0;
    while i + 8 <= n8 {
        let v = _mm256_loadu_ps(values.as_ptr().add(i));
        let d = _mm256_sub_ps(v, vmean);
        let sq = _mm256_mul_ps(d, d);
        let lo = _mm256_cvtps_pd(_mm256_castps256_ps128(sq));
        let hi = _mm256_cvtps_pd(_mm256_extractf128_ps(sq, 1));
        acc += hsum_pd_256(lo) + hsum_pd_256(hi);
        i += 8;
    }
    let mut tail = 0.0f64;
    while i < n {
        let d = values[i] - mean;
        tail += f64::from(d * d);
        i += 1;
    }
    acc + tail
}

/// NEON reduce：`sum_sq_centered = Σ (xᵢ - mean)²` as f64（bit-exact）。
/// 流程：每 4 元素 broadcast mean，`vsubq_f32` 减，`vmulq_f32` 平方，
/// `vcvt_f32_f64` promote 到 f64 lane，`vfmaq_f64` f64 FMA 累加到 `__m128d` accumulator。
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_sq_centered_f32_neon(values: &[f32], mean: f32) -> f64 {
    use std::arch::aarch64::*;
    let n = values.len();
    let n4 = n / 4 * 4;
    let vmean = vdupq_n_f32(mean);
    let mut acc_low = vdupq_n_f64(0.0);
    let mut acc_high = vdupq_n_f64(0.0);
    let mut i = 0;
    while i + 16 <= n4 {
        let v0 = vld1q_f32(values.as_ptr().add(i));
        let v1 = vld1q_f32(values.as_ptr().add(i + 4));
        let v2 = vld1q_f32(values.as_ptr().add(i + 8));
        let v3 = vld1q_f32(values.as_ptr().add(i + 12));
        let d0 = vsubq_f32(v0, vmean);
        let d1 = vsubq_f32(v1, vmean);
        let d2 = vsubq_f32(v2, vmean);
        let d3 = vsubq_f32(v3, vmean);
        let (d0_low, d0_high) = widen_f32x4_to_f64_pairs(vmulq_f32(d0, d0));
        let (d1_low, d1_high) = widen_f32x4_to_f64_pairs(vmulq_f32(d1, d1));
        let (d2_low, d2_high) = widen_f32x4_to_f64_pairs(vmulq_f32(d2, d2));
        let (d3_low, d3_high) = widen_f32x4_to_f64_pairs(vmulq_f32(d3, d3));
        acc_low = vaddq_f64(acc_low, d0_low);
        acc_high = vaddq_f64(acc_high, d0_high);
        acc_low = vaddq_f64(acc_low, d1_low);
        acc_high = vaddq_f64(acc_high, d1_high);
        acc_low = vaddq_f64(acc_low, d2_low);
        acc_high = vaddq_f64(acc_high, d2_high);
        acc_low = vaddq_f64(acc_low, d3_low);
        acc_high = vaddq_f64(acc_high, d3_high);
        i += 16;
    }
    let mut scalar_acc = vaddvq_f64(vaddq_f64(acc_low, acc_high));
    while i + 4 <= n4 {
        let v = vld1q_f32(values.as_ptr().add(i));
        let delta = vsubq_f32(v, vmean);
        let (low, high) = widen_f32x4_to_f64_pairs(vmulq_f32(delta, delta));
        scalar_acc += vaddvq_f64(low) + vaddvq_f64(high);
        i += 4;
    }
    let mut tail = 0.0f64;
    while i < n {
        let d = values[i] - mean;
        tail += f64::from(d * d);
        i += 1;
    }
    scalar_acc + tail
}

#[cfg(test)]
mod tests {
    use super::{
        dot_f32, dot_f32_4_queries, dot_f32_reference_order, sum_f32, sum_sq_centered_f32,
        sum_sq_f32, vec_mad_per_channel_f32, vec_mad_per_channel_f32_broadcast,
    };

    #[test]
    fn dot_f32_4_queries_matches_four_dots_bitwise() {
        for n in [0usize, 1, 3, 7, 8, 15, 16, 33, 64, 513] {
            let q: Vec<f32> = (0..4 * n)
                .map(|index| ((index * 37 + 11) % 251) as f32 / 13.0 - 9.0)
                .collect();
            let k: Vec<f32> = (0..n)
                .map(|index| ((index * 53 + 7) % 199) as f32 / 17.0 - 5.0)
                .collect();
            let actual = dot_f32_4_queries(&q, &k, n);
            for row in 0..4 {
                let expected = dot_f32(&q[row * n..(row + 1) * n], &k, n);
                assert_eq!(actual[row].to_bits(), expected.to_bits(), "n={n} row={row}");
            }
        }
    }

    /// The reference order is the x86 AVX2 tree, written out, so that every
    /// architecture computes the same bits.  On an x86 host with AVX2 and
    /// FMA it has to be bit for bit what `dot_f32` computes -- that is what
    /// makes the audio tower's host numbers unchanged by the switch to it
    /// (COMPLETED_NOTES §1.15).
    #[test]
    fn the_reference_dot_is_the_avx2_dot_bit_for_bit() {
        if !crate::ops::has_avx2_fma() || crate::ops::scalar_mode() {
            return;
        }
        // A deterministic spread, and every length that exercises the tail:
        // the head dim is 64 (no tail), the token count is 104 (no tail),
        // and the short rows have one.
        let mut a = Vec::new();
        let mut b = Vec::new();
        for index in 0..512usize {
            let x = ((index * 37 % 251) as f32 - 125.0) * 0.03125;
            let y = ((index * 91 % 241) as f32 - 120.0) * 0.015625;
            a.push(x);
            b.push(y);
        }
        for n in [
            0usize, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 103, 104, 105, 127, 128, 512,
        ] {
            assert_eq!(
                dot_f32_reference_order(&a, &b, n).to_bits(),
                dot_f32(&a, &b, n).to_bits(),
                "the reference order differs from the AVX2 dot at n = {n}"
            );
        }
    }

    /// Times the BF16 dot product against its scalar and AVX2 halves.
    ///
    /// The AR decode runs one token at a time, so this dot is the whole
    /// projection cost there.
    #[test]
    #[ignore = "timing probe"]
    fn bf16_dot_timing_split() {
        if !crate::ops::has_avx2_fma() {
            return;
        }
        use std::time::Instant;
        let n = 2048usize;
        let mut a = vec![0.01f32; n];
        let mut bytes = vec![0x3fu8; n * 2];
        let mut sink = 0.0f32;

        fn run(
            label: &str,
            mut f: impl FnMut(&[f32], &[u8], usize) -> f32,
            a: &mut Vec<f32>,
            bytes: &mut Vec<u8>,
            n: usize,
            sink: &mut f32,
        ) {
            for it in 0..100 {
                a[0] = it as f32 * 1e-6;
                bytes[0] = (it % 251) as u8;
                *sink += f(a, bytes, n);
            }
            let started = Instant::now();
            for it in 0..1000 {
                a[0] = it as f32 * 1e-6;
                bytes[0] = (it % 251) as u8;
                *sink += f(a, bytes, n);
            }
            let each = started.elapsed() / 1000;
            eprintln!(
                "{label}: {each:?} -> {:.2} G elem/s",
                n as f64 / each.as_secs_f64() / 1e9
            );
        };

        run(
            "scalar",
            |a, b, n| super::dot_bf16_f32_scalar(a, b, n),
            &mut a,
            &mut bytes,
            n,
            &mut sink,
        );
        #[cfg(target_arch = "x86_64")]
        run(
            "avx2",
            |a, b, n| unsafe { super::dot_bf16_f32_avx2(a, b, n) },
            &mut a,
            &mut bytes,
            n,
            &mut sink,
        );
        run(
            "dispatch",
            super::dot_bf16_f32,
            &mut a,
            &mut bytes,
            n,
            &mut sink,
        );
        eprintln!("sink={sink}");
    }

    #[test]
    fn f64_reductions_cover_vector_and_tail_lengths() {
        let values = [
            -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -3.0, -2.0,
            -1.0, 0.0, 1.0, 2.0, 3.0,
        ];
        let expected_sum: f64 = values.iter().map(|&value| f64::from(value)).sum();
        let expected_sq: f64 = values.iter().map(|&value| f64::from(value * value)).sum();
        let expected_centered: f64 = values
            .iter()
            .map(|&value| {
                let delta = value - 1.0;
                f64::from(delta * delta)
            })
            .sum();

        assert_eq!(sum_f32(&values).to_bits(), expected_sum.to_bits());
        assert_eq!(sum_sq_f32(&values).to_bits(), expected_sq.to_bits());
        assert_eq!(
            sum_sq_centered_f32(&values, 1.0).to_bits(),
            expected_centered.to_bits()
        );
    }

    fn mad_per_channel_scalar(y: &mut [f32], x: &[f32], scale: &[f32]) {
        for i in 0..y.len() {
            y[i] += x[i] * scale[i];
        }
    }

    fn mad_broadcast_scalar(y: &mut [f32], x: &[f32], scale: &[f32]) {
        let period = scale.len();
        for i in 0..y.len() {
            y[i] += x[i] * scale[i % period];
        }
    }

    #[test]
    fn vec_mad_per_channel_matches_scalar() {
        let n = 257usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin() * 4.0).collect();
        let scale: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).cos() + 0.5).collect();
        let mut avx2 = vec![1.0f32; n];
        let mut scalar = vec![1.0f32; n];
        vec_mad_per_channel_f32(&mut avx2, &x, &scale);
        mad_per_channel_scalar(&mut scalar, &x, &scale);
        for (i, (a, s)) in avx2.iter().zip(scalar.iter()).enumerate() {
            let denom = s.abs().max(1.0);
            assert!((a - s).abs() / denom < 1e-5, "row {i}: avx2={a} scalar={s}");
        }
    }

    #[test]
    fn vec_mad_per_channel_broadcast_matches_scalar() {
        // VibeVoice encoder shape: y.len() == t * dim, scale.len() == dim.
        let dim = 32usize;
        let t = 7usize;
        let n = t * dim;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 3.0).collect();
        let scale: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.21).cos()).collect();
        let mut simd = vec![0.5f32; n];
        let mut scalar = vec![0.5f32; n];
        vec_mad_per_channel_f32_broadcast(&mut simd, &x, &scale);
        mad_broadcast_scalar(&mut scalar, &x, &scale);
        for (i, (a, s)) in simd.iter().zip(scalar.iter()).enumerate() {
            let denom = s.abs().max(1.0);
            assert!((a - s).abs() / denom < 1e-5, "row {i}: simd={a} scalar={s}");
        }
    }

    #[test]
    fn vec_mad_per_channel_broadcast_handles_non_multiple_dim() {
        // dim = 24 forces the kernel into the scalar tail (NEON/AVX2 needs
        // a multiple-of-4 / multiple-of-8 period).  Tests the fallback path.
        let dim = 24usize;
        let t = 5usize;
        let n = t * dim;
        let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.07 - 3.0).collect();
        let scale: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.13).cos() + 1.0).collect();
        let mut simd = vec![0.1f32; n];
        let mut scalar = vec![0.1f32; n];
        vec_mad_per_channel_f32_broadcast(&mut simd, &x, &scale);
        mad_broadcast_scalar(&mut scalar, &x, &scale);
        for (i, (a, s)) in simd.iter().zip(scalar.iter()).enumerate() {
            let denom = s.abs().max(1.0);
            assert!((a - s).abs() / denom < 1e-5, "row {i}: simd={a} scalar={s}");
        }
    }

    fn bf16_bytes_from_f32(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&value| crate::ops::f32_to_bf16(value).to_le_bytes())
            .collect()
    }

    fn dot_bf16_f32_reference(weight_bytes: &[u8], input: &[f32], n: usize) -> f32 {
        let mut sum = 0.0f32;
        for i in 0..n {
            let bits = u16::from_le_bytes(
                weight_bytes[i * 2..i * 2 + 2]
                    .try_into()
                    .expect("weight slice has uneven bytes"),
            );
            sum += crate::ops::bf16_to_f32(bits) * input[i];
        }
        sum
    }

    /// The reference mirrors the kernel the host actually dispatches: AVX2
    /// keeps one eight-lane accumulator and reduces it with `hsum_ps`, NEON
    /// keeps one four-lane accumulator and reduces it with `vaddvq_f32`, and
    /// the scalar path folds with `sum += w * x`.
    ///
    /// Those are the same terms with different rounding. A reference written
    /// for one of them is wrong on the others: this test used to fold into
    /// four lanes and reduce pairwise -- the NEON shape -- and failed on x86
    /// by one ulp.
    fn dot_bf16_f32_dispatch_reference(weight_bytes: &[u8], input: &[f32], n: usize) -> f32 {
        let weight = |index: usize| {
            let bits = u16::from_le_bytes(
                weight_bytes[index * 2..index * 2 + 2]
                    .try_into()
                    .expect("weight slice has uneven bytes"),
            );
            crate::ops::bf16_to_f32(bits)
        };
        #[cfg(target_arch = "x86_64")]
        if crate::ops::has_avx2_fma() && n >= 8 {
            let mut lanes = [0.0f32; 8];
            let mut i = 0;
            while i + 8 <= n {
                for lane in 0..8 {
                    lanes[lane] = weight(i + lane).mul_add(input[i + lane], lanes[lane]);
                }
                i += 8;
            }
            // `hsum_ps`: the 128-bit halves first, then the two pairs.
            let mut sum = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
                + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
            while i < n {
                sum += weight(i) * input[i];
                i += 1;
            }
            return sum;
        }
        #[cfg(target_arch = "aarch64")]
        if crate::ops::has_neon() && n >= 4 {
            let mut lanes = [0.0f32; 4];
            let mut i = 0;
            while i + 4 <= n {
                for lane in 0..4 {
                    lanes[lane] = weight(i + lane).mul_add(input[i + lane], lanes[lane]);
                }
                i += 4;
            }
            let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            while i < n {
                sum += weight(i) * input[i];
                i += 1;
            }
            return sum;
        }
        dot_bf16_f32_reference(weight_bytes, input, n)
    }

    #[test]
    fn dot_bf16_f32_is_bitwise_stable_against_ascending_reference() {
        // The kernels fold the terms into one accumulator per lane and then
        // reduce the lanes, which keeps the sum's *order* stable for a given
        // ISA. Reassociating is numerically fine in isolation, yet an
        // autoregressive sampler reads a perturbed logit as a different argmax
        // at the top-k boundary and then emits a different token, so the
        // divergence compounds into a different sample. Pin the invariant here
        // rather than trusting the tolerance-based tests above.
        //
        // The reference has to be the reduction the host's kernel performs --
        // see `dot_bf16_f32_dispatch_reference`. It includes FMA contraction,
        // so this compares accumulation *order* rather than asserting parity
        // with the plain `sum +=` scalar loop (that one rounds twice per
        // product and has never been bit-equal to the SIMD path).
        for n in [4usize, 16, 64, 2048, 6144] {
            let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin() * 2.0).collect();
            let weights: Vec<f32> = (0..n).map(|i| (i as f32 * 0.027).cos() - 1.5).collect();
            let weight_bytes = bf16_bytes_from_f32(&weights);
            let simd = super::dot_bf16_f32(&input, &weight_bytes, n);
            let expected = dot_bf16_f32_dispatch_reference(&weight_bytes, &input, n);
            assert_eq!(
                simd.to_bits(),
                expected.to_bits(),
                "n={n}: the dot drifted from the reference of the kernel this \
                 host dispatches (simd={simd}, expected={expected}); keep the \
                 accumulation order and stop reassociating the accumulators",
            );
        }
    }

    #[test]
    fn dot_bf16_f32_matches_scalar_for_aligned_length() {
        let n = 256usize;
        let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin() * 2.0).collect();
        let weights: Vec<f32> = (0..n).map(|i| (i as f32 * 0.027).cos() - 1.5).collect();
        let weight_bytes = bf16_bytes_from_f32(&weights);
        let simd = super::dot_bf16_f32(&input, &weight_bytes, n);
        let scalar = dot_bf16_f32_reference(&weight_bytes, &input, n);
        let denom = scalar.abs().max(1.0);
        assert!((simd - scalar).abs() / denom < 1e-5);
    }

    #[cfg(feature = "parity-trace")]
    #[test]
    fn dot_bf16_f32_respects_scalar_mode() {
        if !crate::ops::scalar_mode() {
            return;
        }
        let n = 256usize;
        let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin() * 2.0).collect();
        let weights: Vec<f32> = (0..n).map(|i| (i as f32 * 0.027).cos() - 1.5).collect();
        let weight_bytes = bf16_bytes_from_f32(&weights);
        let actual = super::dot_bf16_f32(&input, &weight_bytes, n);
        let expected = dot_bf16_f32_reference(&weight_bytes, &input, n);
        assert_eq!(actual.to_bits(), expected.to_bits());
    }

    #[test]
    fn dot_bf16_f32_matches_scalar_for_non_aligned_length() {
        // n = 3420 mirrors Qwen2.5-Omni's FFN_down width (n_in = n_ff = 3420)
        // which the packed BF16×F32 AVX2 kernel refuses because 3420 % 8 != 0.
        // Exercises the per-row dot path used by the BF16 kernel fallback.
        let n = 3420usize;
        let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.011).sin() * 1.5).collect();
        let weights: Vec<f32> = (0..n).map(|i| (i as f32 * 0.019).cos() + 0.5).collect();
        let weight_bytes = bf16_bytes_from_f32(&weights);
        let simd = super::dot_bf16_f32(&input, &weight_bytes, n);
        let scalar = dot_bf16_f32_reference(&weight_bytes, &input, n);
        let denom = scalar.abs().max(1.0);
        assert!(
            (simd - scalar).abs() / denom < 1e-5,
            "non-aligned dot diverged: simd={simd} scalar={scalar}"
        );
    }

    #[test]
    fn dot_bf16_f32_four_rows_preserves_individual_dot_bits() {
        for width in [0, 1, 3, 4, 7, 15, 16, 17, 259, 2048, 6144] {
            let input: Vec<f32> = (0..width * 4 + 1)
                .map(|index| ((index * 29 % 73) as f32 - 36.0) * 0.017)
                .collect();
            let weights: Vec<f32> = (0..width)
                .map(|index| ((index * 17 % 101) as f32 - 50.0) * 0.013)
                .collect();
            let mut bytes = vec![0];
            bytes.extend(bf16_bytes_from_f32(&weights));
            let input = &input[1..];
            let actual = super::dot_bf16_f32_4(input, &bytes[1..], width);
            for row in 0..4 {
                let expected =
                    super::dot_bf16_f32(&input[row * width..(row + 1) * width], &bytes[1..], width);
                assert_eq!(
                    actual[row].to_bits(),
                    expected.to_bits(),
                    "width={width} row={row}"
                );
            }
        }
    }

    #[test]
    fn dot_bf16_f32_handles_short_tail() {
        // Smaller than the AVX2/NEON minimum (8/4 lanes) so we always go
        // through the scalar tail inside the kernel.
        for n in [1usize, 3, 7, 9, 13] {
            let input: Vec<f32> = (0..n).map(|i| (i as f32 * 0.3).sin()).collect();
            let weights: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).cos()).collect();
            let weight_bytes = bf16_bytes_from_f32(&weights);
            let simd = super::dot_bf16_f32(&input, &weight_bytes, n);
            let scalar = dot_bf16_f32_reference(&weight_bytes, &input, n);
            let denom = scalar.abs().max(1.0);
            assert!(
                (simd - scalar).abs() / denom < 1e-5,
                "n={n}: simd={simd} scalar={scalar}"
            );
        }
    }
}
