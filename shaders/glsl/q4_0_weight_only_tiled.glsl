// A workgroup multiplies 64 output channels by 4 * STRIPES F32 rows.
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(std430, binding = 1) readonly buffer W0 { uint data[]; } w0;
layout(std430, binding = 2) readonly buffer W1 { uint data[]; } w1;
layout(std430, binding = 3) readonly buffer W2 { uint data[]; } w2;
layout(push_constant) uniform PC {
    uint input_word; uint block_bytes; uint n_in; uint blocks_per_row;
    uint output0_word; uint rows0; uint output0_stride;
    uint output1_word; uint rows1; uint output1_stride;
    uint output2_word; uint rows2; uint output2_stride;
    uint group_count; uint input_sum_word; uint input_stride; uint weight_bytes;
    uint scales_stride; uint input_sum_stride; uint q8k_stride; uint q8k_scales_stride; uint token_rows;
} pc;
const uint TOKENS = STRIPES * 4u;
const uint CHUNK = 32u;
uint weight_word(uint slot, uint index) {
    if (slot == 0u) return w0.data[index];
    if (slot == 1u) return w1.data[index];
    return w2.data[index];
}
// Each invocation owns one output channel and a strip of tokens.
// Keep its 32 Q4 codes in registers. All columns share the activation tile.
shared vec4 input_stage[CHUNK * STRIPES];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint slot = gl_WorkGroupID.z % pc.group_count;
    uint token_base = (gl_WorkGroupID.z / pc.group_count) * TOKENS;
    uint column = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * 64u + lane;
    uint rows = slot == 0u ? pc.rows0 : (slot == 1u ? pc.rows1 : pc.rows2);
    uint out_word = slot == 0u ? pc.output0_word : (slot == 1u ? pc.output1_word : pc.output2_word);
    uint stride = slot == 0u ? pc.output0_stride : (slot == 1u ? pc.output1_stride : pc.output2_stride);
    vec4 acc[STRIPES];
    for (uint t = 0u; t < STRIPES; t++) acc[t] = vec4(0.0);
    for (uint block = 0u; block < pc.blocks_per_row; block++) {
        // Each 18-byte block begins on one of two half-word boundaries.
        // Keep tail lanes live across both barriers and suppress their stores.
        uint offset = (min(column, rows - 1u) * pc.blocks_per_row + block) * 18u;
        uint first = offset >> 2u;
        uint word = weight_word(slot, first);
        bool high = (offset & 2u) != 0u;
        float scale = unpackHalf2x16(word)[high ? 1u : 0u];
        uint codes[4];
        [[unroll]] for (uint j = 0u; j < 4u; j++) {
            uint next = weight_word(slot, first + j + 1u);
            codes[j] = high ? next : ((word >> 16u) | (next << 16u));
            word = next;
        }
        // Four rows per vector. Consecutive lanes read consecutive
        // elements along the reduction axis.
        for (uint i = lane; i < STRIPES * CHUNK; i += 64u) {
            uint token = token_base + 4u * (i / CHUNK);
            uint k = i % CHUNK;
            vec4 x = vec4(0.0);
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                if (token + j < pc.token_rows) {
                    x[j] = uintBitsToFloat(arena.data[pc.input_word + (token + j) * pc.input_stride + block * CHUNK + k]);
                }
            }
            input_stage[i] = x;
        }
        barrier();
        vec4 partial[STRIPES];
        [[unroll]] for (uint t = 0u; t < STRIPES; t++) partial[t] = vec4(0.0);
        [[unroll]] for (uint i = 0u; i < CHUNK; i++) {
            uint code = codes[(i % 16u) / 4u] >> (8u * (i % 4u) + 4u * (i / 16u));
            float w = scale * float(int(code & 15u) - 8);
            [[unroll]] for (uint t = 0u; t < STRIPES; t++) {
                partial[t] = fma(vec4(w), input_stage[t * CHUNK + i], partial[t]);
            }
        }
        [[unroll]] for (uint t = 0u; t < STRIPES; t++) acc[t] += partial[t];
        barrier();
    }
    if (column < rows) {
        [[unroll]] for (uint t = 0u; t < STRIPES; t++) {
            for (uint j = 0u; j < 4u; j++) {
                uint token = token_base + t * 4u + j;
                if (token < pc.token_rows) {
                    arena.data[out_word + token * stride + column] = floatBitsToUint(acc[t][j]);
                }
            }
        }
    }
}
