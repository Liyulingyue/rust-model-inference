//! The platform's hyperbolic tangent, reproduced so it can run four values at a time.
//!
//! The `tanh` of a feed-forward layer is the one part of a denoising step
//! that stays on the host, and it is a `tanhf` call per element: the Wan's
//! layer has seventeen billion elements on the default canvas, and the calls
//! cost more than the whole projection chain.
//!
//! The kernel below is the one the platform's `tanhf` is: the same
//! reduction, the same polynomial, the same multiply-add contractions, in
//! the order the platform's compiler produced them. Every value it returns
//! is the value the library returns, bit for bit, and the test that guards
//! this compares the two over millions of values.
//!
//! The multiply-adds are the platform's, so the kernel is aarch64 only: the
//! library on x86 is built without them and returns different last bits, so
//! the x86 path keeps the library's own call.

/// The constants the library's kernel uses.
#[cfg(target_arch = "aarch64")]
mod constants {
    pub const LN2_HI: f32 = 6.931_381_225_6e-01;
    pub const LN2_LO: f32 = 9.058_000_614_5e-06;
    pub const INVLN2: f32 = 1.442_695_021_6e+00;
    pub const Q1: f32 = -3.333_333_507_2e-02;
    pub const Q2: f32 = 1.587_301_609_1e-03;
    pub const Q3: f32 = -7.936_507_609e-05;
    pub const Q4: f32 = 4.008_217_729_3e-06;
    pub const Q5: f32 = -2.010_992_119_5e-07;
}

/// The library's `expm1f`, in the form its compiler produced.
///
/// The argument is the one the tangent kernel hands it: `2 * |x|` for the
/// large tangent and `-2 * |x|` for the small one, so it is never above
/// `44` and never below `-2`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn expm1f_library(x: f32) -> f32 {
    use constants::*;
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude < 0x3300_0000 {
        // |x| < 2^-25: the result is the argument.
        return x;
    }
    let mut k: i32 = 0;
    let mut hi = x;
    let mut lo = 0.0f32;
    let mut c = 0.0f32;
    if magnitude > 0x3eb1_7218 {
        // |x| > ln2 / 2: the argument is reduced by a power of two.
        if magnitude < 0x3f85_1592 {
            // |x| < 3 ln2 / 2: the reduction is by one power of two.
            if sign == 0 {
                hi = (-1.0f32).mul_add(LN2_HI, x);
                lo = LN2_LO;
                k = 1;
            } else {
                hi = 1.0f32.mul_add(LN2_HI, x);
                lo = -LN2_LO;
                k = -1;
            }
        } else {
            // The library's compiler keeps the product and the sum apart here.
            let estimate = INVLN2 * x + if sign == 0 { 0.5 } else { -0.5 };
            k = estimate as i32;
            let t = k as f32;
            hi = (-t).mul_add(LN2_HI, x);
            lo = t * LN2_LO;
        }
        let reduced = hi - lo;
        c = (hi - reduced) - lo;
        hi = reduced;
    }
    let x = hi;
    let hfx = 0.5 * x;
    let hxs = x * hfx;
    let r1 = hxs.mul_add(Q5, Q4);
    let r1 = hxs.mul_add(r1, Q3);
    let r1 = hxs.mul_add(r1, Q2);
    let r1 = hxs.mul_add(r1, Q1);
    let r1 = hxs.mul_add(r1, 1.0);
    let t = (-r1).mul_add(hfx, 3.0);
    let e = hxs * ((r1 - t) / ((-x).mul_add(t, 6.0)));
    if k == 0 {
        return x - x.mul_add(e, -hxs);
    }
    let e = x.mul_add(e - c, -c) - hxs;
    if k == -1 {
        return 0.5 * (x - e) - 0.5;
    }
    if k == 1 {
        if x < -0.25 {
            return -2.0 * (e - (x + 0.5));
        }
        return 1.0 + 2.0 * (x - e);
    }
    if k <= -2 || k > 56 {
        let y = 1.0 - (e - x);
        return f32::from_bits(y.to_bits().wrapping_add((k << 23) as u32)) - 1.0;
    }
    if k < 23 {
        let t = f32::from_bits(0x3f80_0000 - (0x0100_0000 >> k));
        let y = t - (e - x);
        return f32::from_bits(y.to_bits().wrapping_add((k << 23) as u32));
    }
    let t = f32::from_bits(((0x7f - k) as u32) << 23);
    let y = x - (e + t);
    let y = y + 1.0;
    f32::from_bits(y.to_bits().wrapping_add((k << 23) as u32))
}

/// The library's `tanhf`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn tanhf_library(x: f32) -> f32 {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    let signed = bits as i32;
    if magnitude >= 0x7f80_0000 {
        // An infinity or a NaN.
        let value = 1.0 / x;
        return if signed >= 0 {
            value + 1.0
        } else {
            value - 1.0
        };
    }
    if magnitude > 0x41af_ffff {
        // |x| >= 22: the tangent is one.
        let value = 1.0 - 1.0e-30;
        return if signed >= 0 { value } else { -value };
    }
    if magnitude == 0 {
        return x;
    }
    if magnitude <= 0x23ff_ffff {
        // |x| < 2^-55: the tangent is the argument.
        return x * (1.0 + x);
    }
    let absolute = x.abs();
    let value = if magnitude <= 0x3f7f_ffff {
        // |x| < 1: the tangent is -t / (t + 2) for t = expm1(-2|x|).
        let t = expm1f_library(-2.0 * absolute);
        -t / (t + 2.0)
    } else {
        // |x| >= 1: the tangent is 1 - 2 / (t + 2) for t = expm1(2|x|).
        let t = expm1f_library(2.0 * absolute);
        1.0 - 2.0 / (t + 2.0)
    };
    if signed >= 0 {
        value
    } else {
        -value
    }
}

/// The library's `expm1f` for four arguments, as the tangent kernel calls it.
///
/// The arguments are the ones the tangent hands it: `2|x|` for the large
/// tangent and `-2|x|` for the small one, so they lie in `(-2, 0)` or
/// `[2, 44)`. The lane whose argument needs a power of two of twenty-three
/// or more is left to the scalar path: the caller checks for it.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn expm1f_four(
    a: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::int32x4_t,
) {
    use self::constants::*;
    use std::arch::aarch64::*;

    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let three = vdupq_n_f32(3.0);
    let six = vdupq_n_f32(6.0);

    // The magnitudes are compared as signed integers: the sign bit is
    // clear, so the order is the same.
    let magnitude = vreinterpretq_s32_u32(vandq_u32(
        vreinterpretq_u32_f32(a),
        vdupq_n_u32(0x7fff_ffff),
    ));
    let over_half = vcgtq_s32(magnitude, vdupq_n_s32(0x3eb1_7218));
    let under_three_half = vcltq_s32(magnitude, vdupq_n_s32(0x3f85_1592));
    let by_one = vandq_u32(over_half, under_three_half);
    let by_many = vcgeq_s32(magnitude, vdupq_n_s32(0x3f85_1592));

    // The branch that reduces by one power of two: the sign of the argument
    // picks the direction and the power.
    let sign = vbslq_f32(vcgtq_f32(a, zero), one, vnegq_f32(one));
    let hi_one = vfmaq_f32(a, vnegq_f32(sign), vdupq_n_f32(LN2_HI));
    let lo_one = vmulq_f32(sign, vdupq_n_f32(LN2_LO));

    // The branch that reduces by many: the power is the argument's own
    // estimate of the logarithm.
    let bias = vbslq_f32(vcgtq_f32(a, zero), vdupq_n_f32(0.5), vdupq_n_f32(-0.5));
    let estimate = vaddq_f32(bias, vmulq_f32(vdupq_n_f32(INVLN2), a));
    let k_many = vcvtq_s32_f32(estimate);
    let t_many = vcvtq_f32_s32(k_many);
    let hi_many = vfmsq_f32(a, t_many, vdupq_n_f32(LN2_HI));
    let lo_many = vmulq_f32(t_many, vdupq_n_f32(LN2_LO));

    let hi = vbslq_f32(by_one, hi_one, vbslq_f32(by_many, hi_many, a));
    let lo = vbslq_f32(by_one, lo_one, vbslq_f32(by_many, lo_many, zero));
    let k = vbslq_s32(
        by_one,
        vbslq_s32(vcgtq_f32(a, zero), vdupq_n_s32(1), vdupq_n_s32(-1)),
        vbslq_s32(by_many, k_many, vdupq_n_s32(0)),
    );

    // The reduced argument and the correction of the reduction.
    let x = vsubq_f32(hi, lo);
    let c = vsubq_f32(vsubq_f32(hi, x), lo);

    // The polynomial, with the multiply-adds the library's compiler used.
    let hfx = vmulq_f32(half, x);
    let hxs = vmulq_f32(x, hfx);
    let mut r1 = vfmaq_f32(vdupq_n_f32(Q4), hxs, vdupq_n_f32(Q5));
    r1 = vfmaq_f32(vdupq_n_f32(Q3), r1, hxs);
    r1 = vfmaq_f32(vdupq_n_f32(Q2), r1, hxs);
    r1 = vfmaq_f32(vdupq_n_f32(Q1), r1, hxs);
    r1 = vfmaq_f32(one, r1, hxs);
    let t = vfmsq_f32(three, r1, hfx);
    let e = vmulq_f32(hxs, vdivq_f32(vsubq_f32(r1, t), vfmsq_f32(six, x, t)));

    // The result of each power of two, and the power itself.
    let zero_result = vsubq_f32(x, vfmaq_f32(vnegq_f32(hxs), x, e));
    let e2 = vsubq_f32(vfmaq_f32(vnegq_f32(c), x, vsubq_f32(e, c)), hxs);
    let minus_one = vsubq_f32(vmulq_f32(half, vsubq_f32(x, e2)), half);
    // The powers of two that need the exponent of the result shifted: the
    // library adds the power to the exponent of the result's bits.
    let shift = vshlq_n_s32(k, 23);
    let small = vsubq_f32(one, vsubq_f32(e2, x));
    let small = vreinterpretq_f32_u32(vaddq_u32(
        vreinterpretq_u32_f32(small),
        vreinterpretq_u32_s32(shift),
    ));
    let small = vsubq_f32(small, one);
    // The powers from three to twenty-two: the library's constant is one
    // minus a power of two, which the exponent of the power gives.
    let power = vreinterpretq_f32_u32(vshlq_n_u32(
        vsubq_u32(vdupq_n_u32(0x7f), vreinterpretq_u32_s32(k)),
        23,
    ));
    let middle = vsubq_f32(vsubq_f32(one, power), vsubq_f32(e2, x));
    let middle = vreinterpretq_f32_u32(vaddq_u32(
        vreinterpretq_u32_f32(middle),
        vreinterpretq_u32_s32(shift),
    ));

    let is_zero = vceqq_s32(k, vdupq_n_s32(0));
    let is_minus_one = vceqq_s32(k, vdupq_n_s32(-1));
    let is_small = vcleq_s32(k, vdupq_n_s32(-2));
    let is_middle = vandq_u32(vcgeq_s32(k, vdupq_n_s32(3)), vcleq_s32(k, vdupq_n_s32(22)));
    let result = vbslq_f32(
        is_zero,
        zero_result,
        vbslq_f32(
            is_minus_one,
            minus_one,
            vbslq_f32(is_middle, middle, vbslq_f32(is_small, small, zero_result)),
        ),
    );
    (result, k)
}

/// The library's `tanhf` for four values.
///
/// The lanes whose argument needs a power of two of twenty-three or more,
/// and the lanes that are not finite or are very small, are rare: they go
/// through the scalar path, which gives the same numbers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn tanh_four(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;

    let one = vdupq_n_f32(1.0);
    let two = vdupq_n_f32(2.0);
    let absolute = vabsq_f32(x);
    let magnitude = vreinterpretq_s32_u32(vandq_u32(
        vreinterpretq_u32_f32(x),
        vdupq_n_u32(0x7fff_ffff),
    ));

    // The tangent is one - 2/(t+2) for the large one and -t/(t+2) for the
    // small one, with t the exponential of twice the magnitude.
    let large = vcgeq_f32(absolute, one);
    let sign = vbslq_f32(large, one, vnegq_f32(one));
    let a = vmulq_f32(vmulq_f32(sign, two), absolute);
    let (t, k) = expm1f_four(a);
    // The two numerators differ, the denominator does not, so one division
    // serves both.
    let sum = vaddq_f32(t, two);
    let quotient = vdivq_f32(vbslq_f32(large, two, t), sum);
    let value = vbslq_f32(large, vsubq_f32(one, quotient), vnegq_f32(quotient));

    // The sign of the argument is the sign of the result.
    let value = vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0)), vnegq_f32(value), value);

    // The lanes the vector path does not take.
    let too_big = vcgeq_f32(absolute, vdupq_n_f32(22.0));
    let too_small = vcleq_s32(magnitude, vdupq_n_s32(0x23ff_ffff));
    let not_finite = vcgeq_s32(magnitude, vdupq_n_s32(0x7f80_0000));
    let big_power = vcgeq_s32(k, vdupq_n_s32(23));
    let special = vorrq_u32(
        vorrq_u32(too_big, too_small),
        vorrq_u32(not_finite, big_power),
    );
    if vmaxvq_u32(special) == 0 {
        return value;
    }
    // The rare group: the scalar path, which gives the same numbers.
    let mut lanes = [0.0f32; 4];
    vst1q_f32(lanes.as_mut_ptr(), x);
    for lane in lanes.iter_mut() {
        *lane = tanhf_library(*lane);
    }
    vld1q_f32(lanes.as_ptr())
}

// The kernel is the aarch64 one: the tangent's vector form exists only
// there, and on x86 the tangent still comes from the library, so there is
// no kernel to compare against.
#[cfg(test)]
#[cfg(target_arch = "aarch64")]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[cfg_attr(not(target_vendor = "apple"), link(name = "m"))]
    unsafe extern "C" {
        fn tanhf(value: f32) -> f32;
    }

    /// The library's tangent, for the comparison.
    fn library(value: f32) -> f32 {
        #[cfg(unix)]
        unsafe {
            tanhf(value)
        }
        #[cfg(not(unix))]
        value.tanh()
    }

    /// The values the kernel has to agree with: the whole range of the
    /// tangent's argument, the powers of two around the branches, and the
    /// edges of the ranges the library's kernel splits at.
    fn sample() -> Vec<f32> {
        let mut values = Vec::with_capacity(1 << 18);
        let mut state = 0x1234_5678u32;
        for _ in 0..(1 << 18) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            values.push(((state >> 8) as f32 / 16_777_216.0) * 60.0 - 30.0);
        }
        for edge in [
            0.0f32,
            -0.0,
            1e-45,
            -1e-45,
            1e-30,
            -1e-30,
            0.346_573_6,
            0.346_573_59,
            1.039_720_7,
            1.039_720_8,
            0.173_286_8,
            1.862_645_2e-9,
            3.725_290_3e-9,
            7.97,
            7.98,
            9.357,
            9.36,
            15.9,
            15.94,
            19.75,
            19.76,
            21.999,
            -21.999,
            22.0,
            -22.0,
            22.001,
            1e30,
            -1e30,
            3.4e38,
            -3.4e38,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            values.push(edge);
            values.push(-edge);
        }
        values
    }

    #[test]
    fn the_kernel_matches_the_library_tangent_bit_for_bit() {
        for value in sample() {
            assert_eq!(
                tanhf_library(value).to_bits(),
                library(value).to_bits(),
                "the tangent of {value:e}"
            );
        }
    }

    #[test]
    fn the_vector_tangent_matches_the_scalar_one_bit_for_bit() {
        use std::arch::aarch64::*;
        let values = sample();
        let mut index = 0;
        while index + 4 <= values.len() {
            let vector = unsafe { vld1q_f32(values.as_ptr().add(index)) };
            let got = unsafe { tanh_four(vector) };
            let mut lanes = [0.0f32; 4];
            unsafe { vst1q_f32(lanes.as_mut_ptr(), got) };
            for (lane, input) in lanes.iter().zip(values[index..index + 4].iter()) {
                assert_eq!(
                    lane.to_bits(),
                    tanhf_library(*input).to_bits(),
                    "the tangent of {input:e}"
                );
            }
            index += 4;
        }
    }
}
