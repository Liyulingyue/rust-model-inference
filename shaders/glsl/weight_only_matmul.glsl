#include "f32_dot.glsl"
#include "iq2xs_tables.glsl"
#include "iq2xxs_tables.glsl"
#include "iq3xxs_tables.glsl"

// Each workgroup decodes one GGUF weight row against up to four F32 tokens.
// Keep weights packed across the upload, cache and dispatch.
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(std430, binding = 1) readonly buffer W0 { uint data[]; } w0;
layout(std430, binding = 2) readonly buffer W1 { uint data[]; } w1;
layout(std430, binding = 3) readonly buffer W2 { uint data[]; } w2;
layout(push_constant) uniform PC {
    uint input_word; uint block_bytes; uint n_in; uint blocks_per_row;
    uint output0_word; uint rows0; uint stride0;
    uint output1_word; uint rows1; uint stride1;
    uint output2_word; uint rows2; uint stride2;
    uint group_count; uint unused; uint input_stride;
    uint reserved[5]; uint token_rows;
    uint expert_count; uint expert_ids_word; uint expert_used; uint expert_slot;
} pc;

uint weight_word(uint slot, uint word) {
    if (slot == 0u) return w0.data[word];
    if (slot == 1u) return w1.data[word];
    return w2.data[word];
}

uint byte_at(uint slot, uint offset) {
    return bitfieldExtract(weight_word(slot, offset / 4u), int(offset % 4u) * 8, 8);
}

float half_at(uint slot, uint offset) {
    // All GGUF block scales start on a 2-byte boundary.
    vec2 pair = unpackHalf2x16(weight_word(slot, offset / 4u));
    return pair[(offset / 2u) % 2u];
}

int signed_byte(uint b) {
    return bitfieldExtract(int(b), 0, 8);
}

uint wshort(uint slot, uint offset) {
    return byte_at(slot, offset) | (byte_at(slot, offset + 1u) << 8u);
}

uint wword4(uint slot, uint offset) {
    return byte_at(slot, offset) | (byte_at(slot, offset + 1u) << 8u)
         | (byte_at(slot, offset + 2u) << 16u) | (byte_at(slot, offset + 3u) << 24u);
}

int i8v(uint b) {
    return b >= 128u ? int(b) - 256 : int(b);
}

// IQ4_NL's 4-bit codebook (same values as `KVALUES_IQ4NL` in iq_tables.rs).
const int KVALUES_IQ4NL[16] = int[16](
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

float decode(uint slot, uint base, uint i) {
    uint size = pc.block_bytes;
    if (size == 2u) return half_at(slot, base); // F16
    if (size == 34u) { // Q8_0
        return half_at(slot, base) * float(signed_byte(byte_at(slot, base + 2u + i)));
    }
    if (size == 18u || size == 20u) { // Q4_0, Q4_1
        uint qs = base + size - 16u;
        int code = int((byte_at(slot, qs + i % 16u) >> (4u * (i / 16u))) & 15u);
        if (size == 18u) return half_at(slot, base) * float(code - 8);
        return half_at(slot, base) * float(code) + half_at(slot, base + 2u);
    }
    if (size == 22u) { // Q5_0
        uint j = i % 16u;
        uint qh = wshort(slot, base + 2u) | (wshort(slot, base + 4u) << 16u);
        uint code;
        if (i < 16u) {
            code = (byte_at(slot, base + 6u + j) & 15u) | (((qh >> j) << 4u) & 0x10u);
        } else {
            code = (byte_at(slot, base + 6u + j) >> 4u) | ((qh >> (j + 12u)) & 0x10u);
        }
        return half_at(slot, base) * float(int(code) - 16);
    }
    if (size == 24u) { // Q5_1
        uint j = i % 16u;
        uint qh = wshort(slot, base + 4u) | (wshort(slot, base + 6u) << 16u);
        uint code;
        if (i < 16u) {
            code = (byte_at(slot, base + 8u + j) & 15u) | (((qh >> j) << 4u) & 0x10u);
        } else {
            code = (byte_at(slot, base + 8u + j) >> 4u) | ((qh >> (j + 12u)) & 0x10u);
        }
        return half_at(slot, base) * float(code) + half_at(slot, base + 2u);
    }
    if (size == 66u) { // IQ2_XXS
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint l = pos / 8u;
        uint j = pos % 8u;
        uint aux_off = base + 2u + ib * 8u;
        uint aux0 = wword4(slot, aux_off);
        uint aux1 = wword4(slot, aux_off + 4u);
        uint gidx = byte_at(slot, aux_off + l);
        uint g = j < 4u ? (IQ2XXS_GRID_LO[gidx] >> (8u * j)) & 0xffu
                        : (IQ2XXS_GRID_HI[gidx] >> (8u * (j - 4u))) & 0xffu;
        uint sb = ksigns((aux1 >> (7u * l)) & 127u);
        int sign = ((sb >> j) & 1u) == 1u ? -1 : 1;
        float db = half_at(slot, base) * (0.5 + float(aux1 >> 28u)) * 0.25;
        return db * float(i8v(g) * sign);
    }
    if (size == 98u) { // IQ3_XXS
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint l = pos / 8u;
        uint j = pos % 8u;
        uint aux = wword4(slot, base + 66u + ib * 4u);
        uint qs_idx = base + 2u + ib * 8u + 2u * l + (j >= 4u ? 1u : 0u);
        uint gidx = byte_at(slot, qs_idx);
        uint g = (IQ3XXS_GRID[gidx] >> (8u * (j % 4u))) & 0xffu;
        uint sb = ksigns((aux >> (7u * l)) & 127u);
        int sign = ((sb >> j) & 1u) == 1u ? -1 : 1;
        float db = half_at(slot, base) * (0.5 + float(aux >> 28u)) * 0.5;
        return db * float(i8v(g) * sign);
    }
    if (size == 84u) { // Q2_K
        uint n = i / 128u;
        uint within = i % 128u;
        uint j = within / 32u;
        uint pos = within % 32u;
        uint l = pos % 16u;
        uint sub = pos / 16u;
        uint scale_idx = n * 8u + j * 2u + sub;
        uint sc = byte_at(slot, base + scale_idx);
        uint qs_idx = n * 32u + sub * 16u + l;
        uint q = (byte_at(slot, base + 16u + qs_idx) >> (j * 2u)) & 3u;
        return half_at(slot, base + 80u) * float(sc & 15u) * float(q)
             - half_at(slot, base + 82u) * float(sc >> 4u);
    }
    if (size == 110u) { // Q3_K
        // 110 is also IQ3_S's block size; the weight-only spec does not
        // enable IQ3_S, so this branch is Q3_K only.
        uint n = i / 128u;
        uint within = i % 128u;
        uint j = within / 32u;
        uint pos = within % 32u;
        uint l = pos % 16u;
        uint sub = pos / 16u;
        uint is = n * 8u + j * 2u + sub;

        // 12 packed scale bytes -> 16 signed 6-bit scales.
        uint b0 = byte_at(slot, base + 96u);
        uint b1 = byte_at(slot, base + 97u);
        uint b2 = byte_at(slot, base + 98u);
        uint b3 = byte_at(slot, base + 99u);
        uint b4 = byte_at(slot, base + 100u);
        uint b5 = byte_at(slot, base + 101u);
        uint b6 = byte_at(slot, base + 102u);
        uint b7 = byte_at(slot, base + 103u);
        uint b8 = byte_at(slot, base + 104u);
        uint b9 = byte_at(slot, base + 105u);
        uint b10 = byte_at(slot, base + 106u);
        uint b11 = byte_at(slot, base + 107u);
        uint aux0 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        uint aux1 = b4 | (b5 << 8u) | (b6 << 16u) | (b7 << 24u);
        uint tmp = b8 | (b9 << 8u) | (b10 << 16u) | (b11 << 24u);
        uint a0 = (aux0 & 0x0f0f0f0fu) | (((tmp >> 0u) & 0x03030303u) << 4u);
        uint a1 = (aux1 & 0x0f0f0f0fu) | (((tmp >> 2u) & 0x03030303u) << 4u);
        uint a2 = ((aux0 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 4u) & 0x03030303u) << 4u);
        uint a3 = ((aux1 >> 4u) & 0x0f0f0f0fu) | (((tmp >> 6u) & 0x03030303u) << 4u);
        uint scale_word = is < 4u ? a0 : (is < 8u ? a1 : (is < 12u ? a2 : a3));
        int scale = i8v((scale_word >> (8u * (is % 4u))) & 0xffu) - 32;

        uint q_off = n * 32u + sub * 16u + l;
        uint q_low = byte_at(slot, base + 32u + q_off) & 3u;
        uint hmask = byte_at(slot, base + sub * 16u + l);
        int q_signed = int(q_low) - ((hmask & (1u << (n * 4u + j))) != 0u ? 0 : 4);
        return half_at(slot, base + 108u) * float(scale * q_signed);
    }
    if (size == 74u) { // IQ2_XS
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint l = pos / 8u;
        uint j = pos % 8u;
        uint q = wshort(slot, base + 2u + (ib * 4u + l) * 2u);
        uint gidx = q & 511u;
        uint sb = ksigns((q >> 9u) & 0x7fu);
        uint g = j < 4u ? (IQ2XS_GRID_LO[gidx] >> (8u * j)) & 0xffu
                        : (IQ2XS_GRID_HI[gidx] >> (8u * (j - 4u))) & 0xffu;
        int sign = ((sb >> j) & 1u) == 1u ? -1 : 1;
        uint sc = byte_at(slot, base + 66u + ib);
        uint ls = l < 2u ? (sc & 15u) : (sc >> 4u);
        float dl = half_at(slot, base) * (0.5 + float(ls)) * 0.25;
        return dl * float(i8v(g) * sign);
    }
    if (size == 136u) { // IQ4_XS
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint j = pos % 16u;
        uint code = pos < 16u ? (byte_at(slot, base + 8u + ib * 16u + j) & 15u)
                              : (byte_at(slot, base + 8u + ib * 16u + j) >> 4u);
        uint scales_h = wshort(slot, base + 2u);
        uint sl = byte_at(slot, base + 4u + ib / 2u);
        uint sl_lo = (sl >> (4u * (ib % 2u))) & 15u;
        uint sh_hi = ((scales_h >> (2u * ib)) & 3u) << 4u;
        int ls = int(sl_lo | sh_hi);
        float dl = half_at(slot, base) * float(ls - 32);
        return dl * float(KVALUES_IQ4NL[code]);
    }
    uint group = i / 32u, lane = i % 32u;
    if (size == 210u) { // Q6_K
        uint quarter = group % 4u;
        uint section = group / 4u;
        uint low = byte_at(slot, base + section * 64u + (quarter % 2u) * 32u + lane);
        uint high = byte_at(slot, base + 128u + section * 32u + lane);
        int code = int(((low >> (4u * (quarter / 2u))) & 15u)
                     | (((high >> (2u * quarter)) & 3u) << 4u)) - 32;
        int scale = signed_byte(byte_at(slot, base + 192u + i / 16u));
        return half_at(slot, base + 208u) * float(scale * code);
    }
    // Q4_K and Q5_K share the same packed six-bit group scales/minima.
    uint scale = byte_at(slot, base + 4u + group % 4u);
    uint minimum = byte_at(slot, base + 8u + group % 4u);
    if (group < 4u) {
        scale &= 63u;
        minimum &= 63u;
    } else {
        uint hi = byte_at(slot, base + 12u + group % 4u);
        scale = (hi & 15u) | ((scale >> 6u) << 4u);
        minimum = (hi >> 4u) | ((minimum >> 6u) << 4u);
    }
    uint qs = base + size - 128u;
    uint code = (byte_at(slot, qs + (group / 2u) * 32u + lane) >> (4u * (group % 2u))) & 15u;
    if (size == 176u) code |= ((byte_at(slot, base + 16u + lane) >> group) & 1u) << 4u;
    return half_at(slot, base) * float(scale * code) - half_at(slot, base + 2u) * float(minimum);
}

#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
// Keep the residual of the low sum to resolve close rounding midpoints.
vec3 accumulate(vec3 sum, float term) {
    vec2 high = add_f32_wide(vec2(sum.x, 0.0), term);
    vec2 low = add_f32_wide(vec2(sum.y, 0.0), high.y);
    precise float tail = sum.z + low.y;
    return vec3(high.x, low.x, tail);
}

float round_sum(vec3 sum) {
    vec2 low = add_f32_wide(vec2(sum.y, 0.0), sum.z);
    vec2 high = add_f32_wide(vec2(sum.x, 0.0), low.x);
    // After cancellation the low residual can outweigh the high residual.
    vec2 residual = add_f32_wide(vec2(high.y, 0.0), low.y);
    vec2 rounded = add_f32_wide(vec2(high.x, 0.0), residual.x);
    if (rounded.y == 0.0) return rounded.x + residual.y;
    if (residual.y == 0.0 || (rounded.y > 0.0) != (residual.y > 0.0)) return rounded.x;
    uint bits = floatBitsToUint(rounded.x);
    float next = uintBitsToFloat((rounded.x > 0.0) == (rounded.y > 0.0) ? bits + 1u : bits - 1u);
    precise float margin = abs(next - rounded.x) * 0.5 - abs(rounded.y);
    if (abs(residual.y) > margin || (abs(residual.y) == margin && (bits & 1u) != 0u)) return next;
    return rounded.x;
}

#endif

shared vec4 partial[64];
shared vec4 residual[64];
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
shared vec4 trailing[64];
#endif

void main() {
    uint slot = gl_WorkGroupID.z % pc.group_count;
    uint batch = pc.expert_count == 0u ? 4u : 1u;
    uint token = batch * (gl_WorkGroupID.z / pc.group_count);
    uint row = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint rows = slot == 0u ? pc.rows0 : (slot == 1u ? pc.rows1 : pc.rows2);
    if (row >= rows) return;
    uint lane = gl_LocalInvocationID.x;
    uint inputs = min(batch, pc.token_rows - token);
    uint weight_row = row;
    if (pc.expert_count != 0u) {
        uint expert = arena.data[pc.expert_ids_word + token * pc.expert_used + pc.expert_slot];
        weight_row += min(expert, pc.expert_count - 1u) * rows;
    }
    uint width = pc.block_bytes == 2u ? 1u : (pc.block_bytes <= 34u ? 32u : 256u);
    vec4 sum = vec4(0.0);
    vec4 low = vec4(0.0);
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
    vec4 tail = vec4(0.0);
#endif
    for (uint k = lane; k < pc.n_in; k += 64u) {
        uint base = (weight_row * pc.blocks_per_row + k / width) * pc.block_bytes;
        float w = decode(slot, base, k % width);
        for (uint t = 0u; t < inputs; ++t) {
            float x = uintBitsToFloat(arena.data[pc.input_word + (token + t) * pc.input_stride + k]);
            precise float product = w * x;
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
            vec3 wide = accumulate(vec3(sum[t], low[t], tail[t]), product);
            sum[t] = wide.x;
            low[t] = wide.y;
            tail[t] = wide.z;
#else
            vec2 wide = add_f32_wide(vec2(sum[t], low[t]), product);
            sum[t] = wide.x;
            low[t] = wide.y;
#endif
        }
    }
    partial[lane] = sum;
    residual[lane] = low;
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
    trailing[lane] = tail;
#endif
    barrier();
    for (uint step = 32u; step > 0u; step /= 2u) {
        if (lane < step) {
            for (uint t = 0u; t < inputs; ++t) {
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
                vec3 wide = accumulate(
                    vec3(partial[lane][t], residual[lane][t], trailing[lane][t]),
                    partial[lane + step][t]);
                wide = accumulate(wide, residual[lane + step][t]);
                wide = accumulate(wide, trailing[lane + step][t]);
                partial[lane][t] = wide.x;
                residual[lane][t] = wide.y;
                trailing[lane][t] = wide.z;
#else
                vec2 wide = add_f32_wide(
                    vec2(partial[lane][t], residual[lane][t]), partial[lane + step][t]);
                partial[lane][t] = wide.x;
                residual[lane][t] = wide.y + residual[lane + step][t];
#endif
            }
        }
        barrier();
    }
    if (lane == 0u) {
        uint output_word = slot == 0u ? pc.output0_word : (slot == 1u ? pc.output1_word : pc.output2_word);
        uint stride = slot == 0u ? pc.stride0 : (slot == 1u ? pc.stride1 : pc.stride2);
        for (uint t = 0u; t < inputs; ++t)
#ifdef WEIGHT_ONLY_EXTENDED_ACCUMULATION
            arena.data[output_word + (token + t) * stride + row] =
                floatBitsToUint(round_sum(vec3(partial[0][t], residual[0][t], trailing[0][t])));
#else
            arena.data[output_word + (token + t) * stride + row] = floatBitsToUint(partial[0][t] + residual[0][t]);
#endif
    }
}
