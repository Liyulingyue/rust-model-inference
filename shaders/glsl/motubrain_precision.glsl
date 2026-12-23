// The BF16 activation contract rounds at layer boundaries. Quantized
// and floating point weight-only models keep their F32 activations.
float activation(float value) {
    if (pc.bf16 == 0u) return value;
    uint bits = floatBitsToUint(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) return value;
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return uintBitsToFloat(bits & 0xffff0000u);
}

float load_value(uint word) {
    return uintBitsToFloat(arena.data[word]);
}
