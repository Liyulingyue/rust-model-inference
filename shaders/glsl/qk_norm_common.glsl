// The Q/K RMS norm shared by the two Q/K norm+RoPE kernels.
//
// `qk_norm_rope.comp` (the NeoX rotation) and `qk_norm_rope_interleaved.comp`
// (the adjacent-pair rotation, used by the Z-Image DiT and by flung) both have
// to agree with the host chain, and they used to *not* agree with each other:
// the interleaved one carried its own copy of the norm, with a hand-inlined
// reciprocal where this one uses the shared helper, and without the `precise`
// marker on the product. Two copies of a rounding-sensitive kernel drift, and
// the copy that drifted was the one whose guard nobody could make run.
//
// This file is the one copy. The including shader declares `arena`, `q_norm`
// and `k_norm` (the same names, the same bindings) before including it, and
// calls `rmi_qk_rms_norm` once per (row, head, kind).
//
// The reduction is serial on purpose: the serial Kahan-style sum is what keeps
// the device's result equal to the host's `rms_norm_inplace`, and that parity
// is worth far more than the throughput of a parallel reduction. `f32_norm.glsl`
// documents what `inverse_sqrt_f32` does and does not guarantee.

shared float inverse_rms;

float rmi_norm_weight(uint kind, uint index, uint q_norm_word, uint k_norm_word) {
    return kind == 0u
        ? uintBitsToFloat(q_norm.data[q_norm_word + index])
        : uintBitsToFloat(k_norm.data[k_norm_word + index]);
}

// Normalize one (row, head) of Q or K in place.
//
// `normalize` is uniform across the workgroup (it is a property of the kind),
// so the barriers below stay in uniform control flow.
void rmi_qk_rms_norm(
    uint base,
    uint kind,
    uint head_dim,
    float eps,
    uint q_norm_word,
    uint k_norm_word,
    bool normalize
) {
    if (!normalize) {
        return;
    }
    uint lane = gl_LocalInvocationID.x;
    // ponytail: serial reduction preserves CPU rounding; parallelize only with exact parity proof.
    if (lane == 0u) {
        precise float sum = 0.0;
        precise float correction = 0.0;
        for (uint index = 0u; index < head_dim; index++) {
            float value = uintBitsToFloat(arena.data[base + index]);
            float square = value * value;
            precise float next = sum + square;
            correction += sum >= square
                ? (sum - next) + square
                : (square - next) + sum;
            sum = next;
        }
        precise float mean_square = (sum + correction) / float(head_dim) + eps;
        inverse_rms = inverse_sqrt_f32(mean_square);
    }
    barrier();
    for (uint index = lane; index < head_dim; index += 64u) {
        float value = uintBitsToFloat(arena.data[base + index]);
        // `precise` keeps the driver from folding the product into an FMA or
        // reassociating it; the host chain multiplies in this order.
        precise float normalized = value * inverse_rms
            * rmi_norm_weight(kind, index, q_norm_word, k_norm_word);
        arena.data[base + index] = floatBitsToUint(normalized);
    }
    barrier();
}
