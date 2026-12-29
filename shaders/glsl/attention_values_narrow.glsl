#include "f16_rounding.glsl"
#include "f16_dot.glsl"
#include "exp_accurate.glsl"
#include "f32_divide.glsl"

layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
#ifdef RMI_EXTERNAL_KV
// The values of this layer live in their own buffer, next to its keys.
layout(std430, binding = 1) readonly buffer Cache { uint data[]; } cache;
#define CACHE_DATA cache.data
// The buffer holds this layer's rows only, so a row's index carries no
// layer term.
#define VALUE_ROW(token) (token)
#else
#define CACHE_DATA arena.data
#define VALUE_ROW(token) (pc.layer * pc.capacity + (token))
#endif
layout(push_constant) uniform PC {
    uint scores_word;
    uint cache_v_word;
    uint output_word;
    uint layer;
    uint sequence_length;
    uint capacity;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint base_position;
    uint rows;
    /// Nonzero when every token is visible; see `softmax.comp`.
    uint full_attention;
    uint reduction_mode;
    /// Nonzero when the V cache holds F16 values packed two per word.
    uint kv_is_f16;
} pc;

void add_pair(inout float high, inout float low, float value) {
    precise float sum = high + value;
    precise float value_virtual = sum - high;
    precise float error = (high - (sum - value_virtual)) + (value - value_virtual) + low;
    high = sum + error;
    low = error - (high - sum);
}

void main() {
    uint row = gl_WorkGroupID.z;
    if (row >= pc.rows) return;
    uint visible = pc.full_attention != 0u ? pc.sequence_length : pc.base_position + row + 1u;
    uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint index = group * 64u + gl_LocalInvocationID.x;
    uint total = pc.q_heads * pc.head_dim;
    if (index >= total) return;
    uint head = index / pc.head_dim;
    uint dimension = index - head * pc.head_dim;
    uint kv_head = head / (pc.q_heads / pc.kv_heads);
    if ((pc.reduction_mode & 256u) != 0u) {
        // Llama keeps query/probabilities in F32 and rescales its online sum.
        precise float maximum = 0.0;
        precise float sum = 0.0;
        precise float output_value = 0.0;
        bool fused = (pc.reduction_mode & 255u) != 0u && dimension < pc.head_dim / 4u * 4u;
        for (uint token = 0u; token < visible; token++) {
            float score = uintBitsToFloat(arena.data[
                pc.scores_word + (row * pc.q_heads + head) * pc.sequence_length + token]);
            if (score > maximum) {
                float rescale = exp_accurate(maximum - score);
                output_value *= rescale;
                sum *= rescale;
                maximum = score;
            }
            float probability = exp_accurate(score - maximum);
            uint element = VALUE_ROW(token) * (pc.kv_heads * pc.head_dim)
                + kv_head * pc.head_dim + dimension;
            float value = pc.kv_is_f16 != 0u
                ? f16_half(CACHE_DATA[pc.cache_v_word + element / 2u], element)
                : round_f16_rte(uintBitsToFloat(CACHE_DATA[pc.cache_v_word + element]));
            precise float product = value * probability;
            output_value = fused ? fma(value, probability, output_value) : output_value + product;
            sum += probability;
        }
        precise float result = output_value * divide_finite_normal(1.0, sum);
        arena.data[pc.output_word + row * total + index] = floatBitsToUint(result);
        return;
    }
    precise float sum = 0.0;
    precise float correction = 0.0;
    precise float accumulators[32];
    for (uint i = 0u; i < 32u; i++) accumulators[i] = 0.0;
    uint width = pc.reduction_mode == 1u ? 32u : pc.reduction_mode == 2u ? 16u : 8u;
    for (uint token = 0u; token < visible; token++) {
        float score = round_f16_rte(uintBitsToFloat(
            arena.data[pc.scores_word + (row * pc.q_heads + head) * pc.sequence_length + token]
        ));
        uint element = VALUE_ROW(token) * (pc.kv_heads * pc.head_dim)
            + kv_head * pc.head_dim + dimension;
        float value = pc.kv_is_f16 != 0u
            ? f16_half(CACHE_DATA[pc.cache_v_word + element / 2u], element)
            : round_f16_rte(uintBitsToFloat(CACHE_DATA[pc.cache_v_word + element]));
        precise float product = score * value;
        if (pc.reduction_mode != 0u) {
            uint lane = token % width;
            accumulators[lane] = pc.reduction_mode == 1u
                ? half_fma(score, value, accumulators[lane])
                : fma(score, value, accumulators[lane]);
        } else {
            add_pair(sum, correction, product);
        }
    }
    if (pc.reduction_mode != 0u) {
        sum = pc.reduction_mode == 1u
            ? reduce_half32(accumulators) : pc.reduction_mode == 2u
            ? reduce_float16(accumulators) : reduce_float8(accumulators);
    }
    arena.data[pc.output_word + row * total + index] = floatBitsToUint(sum + correction);
}
