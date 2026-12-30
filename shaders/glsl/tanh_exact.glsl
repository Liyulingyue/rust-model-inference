// The platform's hyperbolic tangent, as its compiler produced it.
//
// The kernel below is the one the platform's `tanhf` is: the same
// reduction, the same polynomial, the same multiply-add contractions, in
// the order the platform's compiler produced them. Every value it returns
// is the value the library returns, bit for bit.
//
// The host runs the tangent four values at a time, and that kernel's
// expressions are the ones the host's numbers come from. The lanes the
// vector kernel leaves to the scalar one -- the ones above the tangent's
// range, the ones below it, the ones that are not finite and the ones
// whose power of two is twenty-three or more -- take the scalar kernel's
// numbers, exactly as the host's kernel gives them.
//
// The multiply-adds are the platform's, so the numbers are the platform's:
// the host's own tangent is the one this file mirrors (see
// `src/ops/math/tanh_exact.rs`), and the two agree bit for bit.
//
// The fused multiply-add here is `x * y + z`, the way GLSL defines it and
// the way the host's `mul_add` computes it. The host's *vector* kernel
// writes the addend first (`a + b * c`), so its two multiply-adds that
// put the addend in front are written here with the product in front:
// the product and the addend are the same, and the order of the addends
// does not change the rounding.

#ifndef TANH_EXACT_GLSL
#define TANH_EXACT_GLSL

// The constants the library's kernel uses.
const float TANH_LN2_HI = 6.9313812256e-01;
const float TANH_LN2_LO = 9.0580006145e-06;
const float TANH_INVLN2 = 1.4426950216e+00;
const float TANH_Q1 = -3.3333335072e-02;
const float TANH_Q2 = 1.5873016091e-03;
const float TANH_Q3 = -7.936507609e-05;
const float TANH_Q4 = 4.0082177293e-06;
const float TANH_Q5 = -2.0109921195e-07;

// A division that rounds the way the host's division rounds.
//
// The device's single-precision division is allowed to answer with an
// approximation, and the host's division rounds correctly. The double
// precision one rounds correctly, and rounding its result to the single
// precision the host works in gives the same number: the double has more
// than twice the bits the single needs, so the rounding of the rounding
// does not move the answer.
float divide_exact(float a, float b) {
    return float(double(a) / double(b));
}

// The library's `expm1f` for four arguments, as the tangent kernel calls it.
//
// The arguments are the ones the tangent hands it: `2|x|` for the large
// tangent and `-2|x|` for the small one, so they lie in `(-2, 0)` or
// `[2, 44)`. The lane whose argument needs a power of two of twenty-three
// or more is left to the scalar path.
float expm1f_vector_form(float a, out int k_out) {
    uint magnitude = uint(floatBitsToInt(a)) & 0x7fffffffu;
    bool positive = a > 0.0;

    // The branch that reduces by one power of two: the sign of the argument
    // picks the direction and the power.
    float sign = positive ? 1.0 : -1.0;
    precise float hi_one = fma(-sign, TANH_LN2_HI, a);
    precise float lo_one = sign * TANH_LN2_LO;

    // The branch that reduces by many: the power is the argument's own
    // estimate of the logarithm.
    float bias = positive ? 0.5 : -0.5;
    float estimate = bias + TANH_INVLN2 * a;
    int k_many = int(estimate);
    float t_many = float(k_many);
    precise float hi_many = fma(-t_many, TANH_LN2_HI, a);
    precise float lo_many = t_many * TANH_LN2_LO;

    bool over_half = magnitude > 0x3eb17218u;
    bool under_three_half = magnitude < 0x3f851592u;
    bool by_one = over_half && under_three_half;
    bool by_many = magnitude >= 0x3f851592u;

    precise float hi = by_one ? hi_one : (by_many ? hi_many : a);
    precise float lo = by_one ? lo_one : (by_many ? lo_many : 0.0);
    int k = by_one ? (positive ? 1 : -1) : (by_many ? k_many : 0);
    k_out = k;

    // The reduced argument and the correction of the reduction.
    precise float x = hi - lo;
    precise float c = (hi - x) - lo;

    // The polynomial, with the multiply-adds the library's compiler used.
    precise float hfx = 0.5 * x;
    precise float hxs = x * hfx;
    precise float r1 = fma(hxs, TANH_Q5, TANH_Q4);
    r1 = fma(hxs, r1, TANH_Q3);
    r1 = fma(hxs, r1, TANH_Q2);
    r1 = fma(hxs, r1, TANH_Q1);
    r1 = fma(hxs, r1, 1.0);
    precise float t = fma(-r1, hfx, 3.0);
    precise float e = hxs * divide_exact(r1 - t, fma(-x, t, 6.0));

    // The result of each power of two, and the power itself.
    precise float zero_result = x - fma(x, e, -hxs);
    precise float e2 = fma(x, e - c, -c) - hxs;
    precise float minus_one = 0.5 * (x - e2) - 0.5;
    // The powers of two that need the exponent of the result shifted: the
    // library adds the power to the exponent of the result's bits.
    uint shift = uint(k) << 23;
    precise float small = 1.0 - (e2 - x);
    small = uintBitsToFloat(floatBitsToUint(small) + shift);
    small = small - 1.0;
    // The powers from three to twenty-two: the library's constant is one
    // minus a power of two, which the exponent of the power gives.
    float power = uintBitsToFloat(uint(0x7f - uint(k)) << 23);
    precise float middle = (1.0 - power) - (e2 - x);
    middle = uintBitsToFloat(floatBitsToUint(middle) + shift);

    bool is_zero = k == 0;
    bool is_minus_one = k == -1;
    bool is_small = k <= -2;
    bool is_middle = k >= 3 && k <= 22;
    return is_zero ? zero_result
        : (is_minus_one ? minus_one : (is_middle ? middle : (is_small ? small : zero_result)));
}

// The library's `expm1f`, in the form its compiler produced.
//
// The scalar kernel, for the lanes the vector kernel leaves to it.
float expm1f_scalar_form(float x) {
    int bits = floatBitsToInt(x);
    uint magnitude = uint(bits) & 0x7fffffffu;
    bool negative = bits < 0;
    if (magnitude < 0x33000000u) {
        // |x| < 2^-25: the result is the argument.
        return x;
    }
    int k = 0;
    precise float hi = x;
    precise float lo = 0.0;
    precise float c = 0.0;
    if (magnitude > 0x3eb17218u) {
        // |x| > ln2 / 2: the argument is reduced by a power of two.
        if (magnitude < 0x3f851592u) {
            // |x| < 3 ln2 / 2: the reduction is by one power of two.
            if (!negative) {
                hi = fma(-1.0, TANH_LN2_HI, x);
                lo = TANH_LN2_LO;
                k = 1;
            } else {
                hi = fma(1.0, TANH_LN2_HI, x);
                lo = -TANH_LN2_LO;
                k = -1;
            }
        } else {
            // The library's compiler keeps the product and the sum apart here.
            precise float estimate = TANH_INVLN2 * x + (negative ? -0.5 : 0.5);
            k = int(estimate);
            float t = float(k);
            hi = fma(-t, TANH_LN2_HI, x);
            lo = t * TANH_LN2_LO;
        }
        precise float reduced = hi - lo;
        c = (hi - reduced) - lo;
        hi = reduced;
    }
    precise float xx = hi;
    precise float hfx = 0.5 * xx;
    precise float hxs = xx * hfx;
    precise float r1 = fma(hxs, TANH_Q5, TANH_Q4);
    r1 = fma(hxs, r1, TANH_Q3);
    r1 = fma(hxs, r1, TANH_Q2);
    r1 = fma(hxs, r1, TANH_Q1);
    r1 = fma(hxs, r1, 1.0);
    precise float t = fma(-r1, hfx, 3.0);
    precise float e = hxs * divide_exact(r1 - t, fma(-xx, t, 6.0));
    if (k == 0) {
        return xx - fma(xx, e, -hxs);
    }
    precise float e2 = fma(xx, e - c, -c) - hxs;
    if (k == -1) {
        return 0.5 * (xx - e2) - 0.5;
    }
    if (k == 1) {
        if (xx < -0.25) {
            return -2.0 * (e2 - (xx + 0.5));
        }
        precise float doubled = 2.0 * (xx - e2);
        return 1.0 + doubled;
    }
    if (k <= -2 || k > 56) {
        precise float y = 1.0 - (e2 - xx);
        return uintBitsToFloat(floatBitsToUint(y) + (uint(k) << 23)) - 1.0;
    }
    if (k < 23) {
        float scale = uintBitsToFloat(0x3f800000u - (0x01000000u >> uint(k)));
        precise float y = scale - (e2 - xx);
        return uintBitsToFloat(floatBitsToUint(y) + (uint(k) << 23));
    }
    float scale = uintBitsToFloat(uint(0x7f - k) << 23);
    precise float y = xx - (e2 + scale);
    y = y + 1.0;
    return uintBitsToFloat(floatBitsToUint(y) + (uint(k) << 23));
}

// The library's `tanhf`, in the scalar form its compiler produced.
float tanhf_scalar_form(float x) {
    int bits = floatBitsToInt(x);
    uint magnitude = uint(bits) & 0x7fffffffu;
    if (magnitude >= 0x7f800000u) {
        // An infinity or a NaN.
        float value = 1.0 / x;
        return bits >= 0 ? value + 1.0 : value - 1.0;
    }
    if (magnitude > 0x41afffffu) {
        // |x| >= 22: the tangent is one.
        float value = 1.0 - 1.0e-30;
        return bits >= 0 ? value : -value;
    }
    if (magnitude == 0u) {
        return x;
    }
    if (magnitude <= 0x23ffffffu) {
        // |x| < 2^-55: the tangent is the argument.
        precise float value = x * (1.0 + x);
        return value;
    }
    float absolute = abs(x);
    float value;
    if (magnitude <= 0x3f7fffffu) {
        // |x| < 1: the tangent is -t / (t + 2) for t = expm1(-2|x|).
        float t = expm1f_scalar_form(-2.0 * absolute);
        precise float quotient = divide_exact(-t, t + 2.0);
        value = quotient;
    } else {
        // |x| >= 1: the tangent is 1 - 2 / (t + 2) for t = expm1(2|x|).
        float t = expm1f_scalar_form(2.0 * absolute);
        precise float quotient = divide_exact(2.0, t + 2.0);
        value = 1.0 - quotient;
    }
    return bits >= 0 ? value : -value;
}

// The library's `tanhf` for four values.
//
// The lanes outside the vector kernel's range (above 22 in magnitude, or
// below 2^-55, or not finite) and the lanes whose argument needs a power
// of two of twenty-three or more are rare: they go through the scalar
// kernel, which gives the same numbers.
float tanhf_exact(float x) {
    // The tangent is one - 2/(t+2) for the large one and -t/(t+2) for the
    // small one, with t the exponential of twice the magnitude.
    float absolute = abs(x);
    bool large = absolute >= 1.0;
    float sign = large ? 1.0 : -1.0;
    precise float a = (sign * 2.0) * absolute;
    int k;
    float t = expm1f_vector_form(a, k);
    uint magnitude = uint(floatBitsToInt(x)) & 0x7fffffffu;
    bool too_big = magnitude > 0x41afffffu;
    bool too_small = magnitude <= 0x23ffffffu;
    bool not_finite = magnitude >= 0x7f800000u;
    bool big_power = k >= 23;
    if (too_big || too_small || not_finite || big_power) {
        return tanhf_scalar_form(x);
    }
    precise float sum = t + 2.0;
    // The division is the one the host's kernel does, and the host's
    // division rounds correctly: `precise` keeps the device's from
    // answering with an approximation.
    precise float quotient = divide_exact(large ? 2.0 : t, sum);
    precise float value = large ? (1.0 - quotient) : -quotient;
    return x < 0.0 ? -value : value;
}

#endif
