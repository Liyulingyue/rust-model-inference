// The exponential, transcription of the host's `exp_exact`.
//
// libc's `expf` is platform dependent: the glibc and the UCRT implementations
// differ by about one ULP on a few percent of the inputs, so a transcription
// of it would need one shader per platform -- the same trouble the audio
// tower's `erf` had (TODO-146).  The host therefore computes the exponential
// in f64 instead (`src/ops/math/exp.rs::exp_exact`), and this file
// transcribes that:
//
//   n = round(x * log2(e)),  r = x - n * ln2,  exp(x) = 2**n * exp(r)
//
// with `exp(r)` a Taylor polynomial evaluated by Horner, and one rounding to
// f32 at the very end.  The result is the correctly rounded exponential on
// every platform.
//
// The arithmetic order is the host's, written out; `precise` keeps the
// compiler from reassociating it or contracting it into a fused multiply-add.
// The `ln 2` is split the way fdlibm splits it, so that `x - n * ln2` keeps
// its precision for the whole range.

const double EXP_EXACT_LOG2_E = 1.4426950408889634lf;
const double EXP_EXACT_LN2_HI = 0.69314718036912384lf;
const double EXP_EXACT_LN2_LO = 1.9082149292705877e-10lf;
const double EXP_EXACT_COEFFS[16] = double[16](
    1.00000000000000000lf,
    1.00000000000000000lf,
    5.00000000000000000e-1lf,
    1.66666666666666657e-1lf,
    4.16666666666666644e-2lf,
    8.33333333333333322e-3lf,
    1.38888888888888894e-3lf,
    1.98412698412698413e-4lf,
    2.48015873015873016e-5lf,
    2.75573192239858925e-6lf,
    2.75573192239858883e-7lf,
    2.50521083854417202e-8lf,
    2.08767569878681002e-9lf,
    1.60590438368216133e-10lf,
    1.14707455977297245e-11lf,
    7.64716373181981641e-13lf
);

float exp_exact(float x) {
    if (isnan(x)) return x;
    if (x > 88.72283935546875) return 1.0 / 0.0;
    if (x < -103.97208404541016) return 0.0;

    precise double scaled = EXP_EXACT_LOG2_E * double(x);
    precise double rounded = roundEven(scaled);
    precise int n = int(rounded);
    precise double nf = double(n);
    precise double high = double(x) - nf * EXP_EXACT_LN2_HI;
    precise double r = high - nf * EXP_EXACT_LN2_LO;

    precise double polynomial = EXP_EXACT_COEFFS[15];
    for (int index = 14; index >= 0; index--) {
        precise double product = polynomial * r;
        polynomial = product + EXP_EXACT_COEFFS[index];
    }

    // 2**n, built from the exponent field: n is inside [-150, 128] here.
    precise double scale = packDouble2x32(uvec2(0u, uint(n + 1023) << 20u));
    precise double value = polynomial * scale;
    // The host zeroes the subnormal range: a device may flush a subnormal and
    // a host may not, and the softmax must not depend on which.
    if (value < 1.1754943508222875e-38lf) return 0.0;
    return float(value);
}
