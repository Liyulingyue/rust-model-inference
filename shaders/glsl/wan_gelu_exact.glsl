// The Wan's GELU, with the platform's own tangent.
//
// The host's GELU is `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))`
// and its tangent is the platform's `tanhf`. The function below is the same
// arithmetic in the same order, so every value it returns is the value the
// host returns, bit for bit.
//
// The tangent's own file (`tanh_exact.glsl`) carries the platform's
// constants and the platform's multiply-adds.

#ifndef WAN_GELU_EXACT_GLSL
#define WAN_GELU_EXACT_GLSL

#include "tanh_exact.glsl"

// The cubic's coefficient and the square root of two over pi, as the host
// computes them.
const float GELU_CUBIC = 0.044715;
const float GELU_SQRT_2_OVER_PI = 0.7978845238685608;

// The host's GELU, bit for bit.
//
// The host computes the tangent four values at a time, and the tangent's
// own file carries that kernel. The two values the host's arithmetic
// cannot reach with it -- the infinities and the NaNs -- are the ones the
// host's own arithmetic settles: the negative infinity is multiplied by
// zero and leaves the quiet NaN, the positive one stays an infinity, and a
// NaN keeps its payload with the quiet bit set.
float wan_gelu_exact(float x) {
    int bits = floatBitsToInt(x);
    uint magnitude = uint(bits) & 0x7fffffffu;
    if (magnitude > 0x7f800000u) {
        // A NaN.
        return uintBitsToFloat(uint(bits) | 0x00400000u);
    }
    if (magnitude == 0x7f800000u) {
        // An infinity.
        return bits < 0 ? uintBitsToFloat(0x7fc00000u) : x;
    }
    precise float square = x * x;
    precise float cube = square * x;
    precise float cubic = GELU_CUBIC * cube;
    precise float linear = x + cubic;
    precise float inner = GELU_SQRT_2_OVER_PI * linear;
    float activation = tanhf_exact(inner);
    precise float one_plus = 1.0 + activation;
    precise float product = x * one_plus;
    return 0.5 * product;
}

#endif
