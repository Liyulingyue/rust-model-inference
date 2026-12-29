#include "f32_divide.glsl"
#include "f32_norm.glsl"

// RMS normalisation, one workgroup per row.
//
// The reduction used to run on lane 0 alone: every workgroup has 64 lanes, and
// 63 of them waited at the barrier while one lane walked `count` elements through
// a serial Kahan chain. At the DiT's shape that is 1056 rows x 3840 elements
// each, and it is where the QKV chain's non-matmul time was going.
//
// The sum of squares is now a 64-lane tree reduction. The correction term is
// kept, because this kernel's output feeds the QKV projection and the change
// has to stay within the same rounding the CPU path produces -- a plain
// reassociation of the same products is a different thing from a plain sum, and
// the caller compares against the CPU block.

layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(std430, binding = 1) readonly buffer Weight { uint data[]; } weight;
layout(push_constant) uniform PC {
    uint input_word;
    uint weight_word;
    uint output_word;
    uint count;
    uint vectors;
    float eps;
    uint input_stride;
    uint output_stride;
} pc;

shared float partial[64];
shared float partial_correction[64];
shared float inverse_rms;

void main() {
    uint vector_index = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    if (vector_index >= pc.vectors) return;
    uint lane = gl_LocalInvocationID.x;
    uint base = vector_index * pc.input_stride;
    uint output_base = vector_index * pc.output_stride;

#include "rms_norm_reduce.glsl"
    for (uint index = lane; index < pc.count; index += 64u) {
        float value = uintBitsToFloat(arena.data[pc.input_word + base + index]);
        float scale = uintBitsToFloat(weight.data[pc.weight_word + index]);
        precise float normalized = value * inverse_rms * scale;
        arena.data[pc.output_word + output_base + index] = floatBitsToUint(normalized);
    }
}
