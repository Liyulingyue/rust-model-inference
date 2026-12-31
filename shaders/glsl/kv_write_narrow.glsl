#include "f16_rounding.glsl"

layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
#ifdef RMI_EXTERNAL_KV
// The cache of this layer lives in its own buffer, next to the arena's
// delta: the whole cache is larger than a single storage buffer may be,
// but one layer's is not.
layout(std430, binding = 1) buffer Cache { uint data[]; } cache;
#define CACHE_DATA cache.data
// The buffer holds this layer's rows only, so a row's index carries no
// layer term.
#define CACHE_ROW (pc.base_position + row)
#else
#define CACHE_DATA arena.data
#define CACHE_ROW (pc.layer * pc.capacity + pc.base_position + row)
#endif
layout(push_constant) uniform PC {
    uint k_word;
    uint v_word;
    uint cache_k_word;
    uint cache_v_word;
    uint delta_k_word;
    uint delta_v_word;
    uint layer;
    uint base_position;
    uint capacity;
    uint kv_count;
    uint rows;
    /// Distance between the first element of consecutive source rows. A QKV
    /// projection puts q, k and v side by side in every row, so its k and v
    /// halves sit `q_heads * head_dim` apart in memory rather than `kv_count`
    /// apart. Equal to `kv_count` for the contiguous KV projections.
    uint source_stride;
    /// Nonzero when the caches hold F16 values packed two per word.
    ///
    /// The keys and the values are F16 either way -- they are rounded here,
    /// because the projection that produced them was an F16 one -- so packing
    /// them changes nothing about the numbers, only how many bytes move.
    uint kv_is_f16;
} pc;

void main() {
    uint row = gl_WorkGroupID.z;
    if (row >= pc.rows) return;
    uint group = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint index = group * 64u + gl_LocalInvocationID.x;
    if (pc.kv_is_f16 != 0u) {
        // Two values share a word, so one thread writes a whole word rather
        // than racing for half of it.
        uint pair = index * 2u;
        if (pair >= pc.kv_count) return;
        uint cache_index = CACHE_ROW * (pc.kv_count / 2u) + pair / 2u;
        uint delta_index = (pc.layer * pc.rows + row) * (pc.kv_count / 2u) + pair / 2u;
        uint source_index = row * pc.source_stride + pair;
        uint key = f32_to_f16_rte(uintBitsToFloat(arena.data[pc.k_word + source_index]));
        uint value = f32_to_f16_rte(uintBitsToFloat(arena.data[pc.v_word + source_index]));
        uint key_next =
            f32_to_f16_rte(uintBitsToFloat(arena.data[pc.k_word + source_index + 1u]));
        uint value_next =
            f32_to_f16_rte(uintBitsToFloat(arena.data[pc.v_word + source_index + 1u]));
        CACHE_DATA[pc.cache_k_word + cache_index] = key | (key_next << 16u);
        CACHE_DATA[pc.cache_v_word + cache_index] = value | (value_next << 16u);
        arena.data[pc.delta_k_word + delta_index] = key | (key_next << 16u);
        arena.data[pc.delta_v_word + delta_index] = value | (value_next << 16u);
        return;
    }
    if (index >= pc.kv_count) return;
    uint cache_index = CACHE_ROW * pc.kv_count + index;
    uint delta_index = (pc.layer * pc.rows + row) * pc.kv_count + index;
    uint source_index = row * pc.source_stride + index;
    float key_f32 = uintBitsToFloat(arena.data[pc.k_word + source_index]);
    float value_f32 = uintBitsToFloat(arena.data[pc.v_word + source_index]);
    uint key = floatBitsToUint(round_f16_rte(key_f32));
    uint value = floatBitsToUint(round_f16_rte(value_f32));
    CACHE_DATA[pc.cache_k_word + cache_index] = key;
    CACHE_DATA[pc.cache_v_word + cache_index] = value;
    arena.data[pc.delta_k_word + delta_index] = key;
    arena.data[pc.delta_v_word + delta_index] = value;
}
