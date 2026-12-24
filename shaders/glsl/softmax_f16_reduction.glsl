void add_pair(
    inout float high,
    inout float low,
    float other_high,
    float other_low
) {
    precise float sum = high + other_high;
    precise float other_virtual = sum - high;
    precise float error =
        (high - (sum - other_virtual)) + (other_high - other_virtual);
    error += low + other_low;
    high = sum + error;
    low = error - (high - sum);
}

float softmax_inverse(float high, float low) {
    precise float inverse = 1.0 / high;
    precise float residual = fma(-high, inverse, 1.0);
    // Keep the compensated low term out of FMA: RADV can contract this
    // sub-ULP product away even under `precise`, which changes F16 ties.
    precise float inverse_low = -low * inverse;
    residual = residual + inverse_low;
    precise float result = fma(residual, inverse, inverse);
    // Some drivers contract the tiny compensated term away inside FMA.
    // Add it explicitly before choosing the nearest F32 reciprocal.
    precise float current_residual = fma(-high, result, 1.0);
    precise float current_low = -low * result;
    current_residual = current_residual + current_low;
    uint next_bits = floatBitsToUint(result) + 1u;
    precise float next_inverse = uintBitsToFloat(next_bits);
    precise float next_residual = fma(-high, next_inverse, 1.0);
    precise float next_low = -low * next_inverse;
    next_residual = next_residual + next_low;
    if (abs(next_residual) < abs(current_residual)) result = next_inverse;
    return result;
}
