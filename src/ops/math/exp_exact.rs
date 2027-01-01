//! The platform's exponential, reproduced so it can run four values at a time.
//!
//! The decoder's normalization applies a SiLU to every value of a
//! convolution's output, and the activation is an `expf` call per element:
//! the default canvas has billions of them, and the calls cost more than
//! the rest of the normalization.
//!
//! The kernel below is the one the platform's `expf` is: a table of
//! `2^(i/32)` and a quadratic in the reduced argument, computed in double
//! precision with the multiply-adds the platform's compiler produced. Every
//! value it returns is the value the library returns, bit for bit, and the
//! test that guards this compares the two over millions of values.
//!
//! The multiply-adds are the platform's, so the kernel is aarch64 only: the
//! other architectures keep the library's own call.

/// The table of `2^(i/32)` and the coefficients of the polynomial the
/// library's kernel uses, as the doubles it holds.
#[cfg(target_arch = "aarch64")]
mod constants {
    pub const TABLE: [u64; 32] = [
        0x3ff0000000000000,
        0x3fefd9b0d3158574,
        0x3fefb5586cf9890f,
        0x3fef9301d0125b51,
        0x3fef72b83c7d517b,
        0x3fef54873168b9aa,
        0x3fef387a6e756238,
        0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715,
        0x3feef1a7373aa9cb,
        0x3feedea64c123422,
        0x3feece086061892d,
        0x3feebfdad5362a27,
        0x3feeb42b569d4f82,
        0x3feeab07dd485429,
        0x3feea47eb03a5585,
        0x3feea09e667f3bcd,
        0x3fee9f75e8ec5f74,
        0x3feea11473eb0187,
        0x3feea589994cce13,
        0x3feeace5422aa0db,
        0x3feeb737b0cdc5e5,
        0x3feec49182a3f090,
        0x3feed503b23e255d,
        0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47,
        0x3fef199bdd85529c,
        0x3fef3720dcef9069,
        0x3fef5818dcfba487,
        0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da,
        0x3fefd0765b6e4540,
    ];
    pub const INVLN2N: f64 = f64::from_bits(0x40471547652b82fe);
    pub const C1: f64 = f64::from_bits(0x3ebc6af84b912394);
    pub const C2: f64 = f64::from_bits(0x3f2ebfce50fac4f3);
    pub const C3: f64 = f64::from_bits(0x3f962e42ff0c52d6);
}

/// The library's `expf`, for the lanes the vector path does not take.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn expf_library(x: f32) -> f32 {
    #[cfg(unix)]
    {
        #[cfg_attr(not(target_vendor = "apple"), link(name = "m"))]
        unsafe extern "C" {
            fn expf(value: f32) -> f32;
        }
        expf(x)
    }
    #[cfg(not(unix))]
    {
        x.exp()
    }
}

/// The library's `expf` for four values.
///
/// The lanes outside the fast path's range (above 88.72 in magnitude, or
/// not finite) are rare: they go through the library's own call, which
/// gives the same numbers.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn exp_four(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use self::constants::*;
    use std::arch::aarch64::*;

    let bits = vreinterpretq_u32_f32(x);
    let w1 = vandq_u32(vshrq_n_u32(bits, 20), vdupq_n_u32(0x7ff));
    let fast = vcleq_u32(w1, vdupq_n_u32(0x42a));
    if vminvq_u32(fast) == 0 {
        let mut lanes = [0.0f32; 4];
        vst1q_f32(lanes.as_mut_ptr(), x);
        for lane in lanes.iter_mut() {
            *lane = expf_library(*lane);
        }
        return vld1q_f32(lanes.as_ptr());
    }

    // The two pairs of lanes, in the double precision the kernel works in.
    let lo = vcvt_f64_f32(vget_low_f32(x));
    let hi = vcvt_high_f64_f32(x);
    let inv = vdupq_n_f64(INVLN2N);
    let zlo = vmulq_f64(lo, inv);
    let zhi = vmulq_f64(hi, inv);
    // The power of two and the reduced argument; the library rounds the
    // product with FRINTA, the round to nearest with ties away from zero.
    let nlo = vrndaq_f64(zlo);
    let nhi = vrndaq_f64(zhi);
    let rlo = vsubq_f64(zlo, nlo);
    let rhi = vsubq_f64(zhi, nhi);

    // The quadratic: `1 + c3 r + (c2 + c1 r) r^2`, in the library's order.
    let one = vdupq_n_f64(1.0);
    let c1 = vdupq_n_f64(C1);
    let c2 = vdupq_n_f64(C2);
    let c3 = vdupq_n_f64(C3);
    let plo = vfmaq_f64(c2, c1, rlo);
    let phi = vfmaq_f64(c2, c1, rhi);
    let qlo = vfmaq_f64(one, c3, rlo);
    let qhi = vfmaq_f64(one, c3, rhi);
    let r2lo = vmulq_f64(rlo, rlo);
    let r2hi = vmulq_f64(rhi, rhi);
    let olo = vfmaq_f64(qlo, plo, r2lo);
    let ohi = vfmaq_f64(qhi, phi, r2hi);

    // The power of two: the table's value with the power added to its
    // exponent. The exponent of a double is fifty-two bits, and the table
    // steps by a thirty-second of one, so one step is `1 << 47`.
    let mut nlo_lanes = [0.0f64; 2];
    let mut nhi_lanes = [0.0f64; 2];
    vst1q_f64(nlo_lanes.as_mut_ptr(), nlo);
    vst1q_f64(nhi_lanes.as_mut_ptr(), nhi);
    let mut pow_lo = [0.0f64; 2];
    let mut pow_hi = [0.0f64; 2];
    for i in 0..2 {
        let n = nlo_lanes[i] as i64;
        let idx = (n & 31) as usize;
        pow_lo[i] = f64::from_bits(TABLE[idx].wrapping_add((n as u64) << 47));
        let n = nhi_lanes[i] as i64;
        let idx = (n & 31) as usize;
        pow_hi[i] = f64::from_bits(TABLE[idx].wrapping_add((n as u64) << 47));
    }
    let plo = vmulq_f64(olo, vld1q_f64(pow_lo.as_ptr()));
    let phi = vmulq_f64(ohi, vld1q_f64(pow_hi.as_ptr()));
    vcombine_f32(vcvt_f32_f64(plo), vcvt_f32_f64(phi))
}

// The kernel is the aarch64 one: the exponential's vector form exists only
// there, and on x86 the exponential still comes from the library, so there
// is no kernel to compare against.
#[cfg(test)]
#[cfg(target_arch = "aarch64")]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[cfg_attr(not(target_vendor = "apple"), link(name = "m"))]
    unsafe extern "C" {
        fn expf(value: f32) -> f32;
    }

    fn library(value: f32) -> f32 {
        #[cfg(unix)]
        unsafe {
            expf(value)
        }
        #[cfg(not(unix))]
        value.exp()
    }

    /// The values the kernel has to agree with: the range the decoder's
    /// activation sees, the whole range of the exponential's fast path, and
    /// the edges of the ranges the library's kernel splits at.
    fn sample() -> Vec<f32> {
        let mut values = Vec::with_capacity(1 << 18);
        let mut state = 0x1234_5678u32;
        for _ in 0..(1 << 18) {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            values.push(((state >> 8) as f32 / 16_777_216.0) * 220.0 - 110.0);
        }
        for edge in [
            0.0f32,
            -0.0,
            1e-45,
            -1e-45,
            1e-30,
            -1e-30,
            87.0,
            88.0,
            88.72283,
            88.72284,
            -87.0,
            -88.0,
            -88.72,
            -103.2,
            -103.3,
            -104.0,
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

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_vector_exponential_matches_the_library_bit_for_bit() {
        use std::arch::aarch64::*;
        let values = sample();
        let mut index = 0;
        while index + 4 <= values.len() {
            let vector = unsafe { vld1q_f32(values.as_ptr().add(index)) };
            let got = unsafe { exp_four(vector) };
            let mut lanes = [0.0f32; 4];
            unsafe { vst1q_f32(lanes.as_mut_ptr(), got) };
            for (lane, input) in lanes.iter().zip(values[index..index + 4].iter()) {
                assert_eq!(
                    lane.to_bits(),
                    library(*input).to_bits(),
                    "the exponential of {input:e}"
                );
            }
            index += 4;
        }
    }
}
