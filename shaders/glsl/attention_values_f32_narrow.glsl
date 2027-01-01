#include "f16_rounding.glsl"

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

// F32 reduction of the attention probabilities, split out of
// `attention_values.comp` because that kernel also serves the decoder
// reductions that stream into 8, 16 or 32 accumulators. Those need the
// accumulator array and the per-token lane arithmetic; reduction mode 0 never
// reads them, and paying for them costs the Z-Image DiT about 15% of its
// attention phase (17.6 s vs 15.3 s over four steps at 512x512) because every
// output element zeroes 32 registers before its token loop.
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
    precise float sum = 0.0;
    precise float correction = 0.0;
    for (uint token = 0u; token < visible; token++) {
        float score = round_f16_rte(uintBitsToFloat(
            arena.data[pc.scores_word + (row * pc.q_heads + head) * pc.sequence_length + token]
        ));
        uint element = VALUE_ROW(token) * (pc.kv_heads * pc.head_dim)
            + kv_head * pc.head_dim + dimension;
        float value = pc.kv_is_f16 != 0u
            ? f16_half(CACHE_DATA[pc.cache_v_word + element / 2u], element)
            : round_f16_rte(uintBitsToFloat(CACHE_DATA[pc.cache_v_word + element]));
        // Keep the product out of `add_pair` as a named `precise` temporary:
        // passing the expression inline lets glslang contract it into an FMA
        // inside the pair, which moves the image by up to one 8-bit level.
        precise float product = score * value;
        add_pair(sum, correction, product);
    }
    arena.data[pc.output_word + row * total + index] = floatBitsToUint(sum + correction);
}
