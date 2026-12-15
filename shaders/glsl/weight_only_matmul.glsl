#include "f32_dot.glsl"
#include "iq2xs_tables.glsl"
#include "iq2xxs_tables.glsl"
#include "iq3xxs_tables.glsl"
#include "iq2s_tables.glsl"
#include "iq3s_tables.glsl"
#include "iq1s_tables.glsl"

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

float half_from_u16(uint bits) {
    return unpackHalf2x16(bits).x;
}

int signed_byte(uint b) {
    return bitfieldExtract(int(b), 0, 8);
}

uint wshort(uint slot, uint offset) {
    return byte_at(slot, offset) | (byte_at(slot, offset + 1u) << 8u);
}

float bf16_at(uint slot, uint plane_byte, uint index) {
    uint byte = plane_byte + index * 2u;
    return uintBitsToFloat(wshort(slot, byte) << 16u);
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

// NVFP4's E2M1 codebook and UE4M3 scale decoding.
const int E2M1_DOUBLED[16] = int[16](0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);

float nvfp4_scale(uint code) {
    if (code == 0u || code == 127u) return 0.0;
    uint exponent = (code >> 3u) & 15u;
    uint mantissa = code & 7u;
    if (exponent == 0u) return float(mantissa) / 1024.0;
    return float((8u + mantissa) << exponent) / 2048.0;
}

float decode(uint slot, uint base, uint i) {
    uint size = pc.block_bytes;
    if (size == 2u) return half_at(slot, base); // F16
    if (size == 34u) { // Q8_0
        return half_at(slot, base) * float(signed_byte(byte_at(slot, base + 2u + i)));
    }
    if (size == 18u && pc.reserved[0] == 6u) { // IQ4_NL
        uint j = i % 16u;
        uint code = (byte_at(slot, base + 2u + j) >> (4u * (i / 16u))) & 15u;
        return half_at(slot, base) * float(KVALUES_IQ4NL[code]);
    }
    if (size == 18u && pc.reserved[0] == 2u) { // Q1_0
        float d = half_at(slot, base);
        uint bit = (byte_at(slot, base + 2u + i / 8u) >> (i % 8u)) & 1u;
        return bit != 0u ? d : -d;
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
    if (size == 36u || size == 68u) {
        if (pc.reserved[0] == 4u || pc.reserved[0] == 5u) { // MLX affine
            uint bits = pc.reserved[0] == 4u ? 4u : 8u;
            uint block_index = base / pc.block_bytes;
            uint row = block_index / pc.blocks_per_row;
            uint group = block_index % pc.blocks_per_row;
            uint col = group * 64u + i;
            uint rows = slot == 0u ? pc.rows0 : (slot == 1u ? pc.rows1 : pc.rows2);
            uint packed_bytes = rows * (pc.n_in * bits / 8u);
            uint bias_byte = packed_bytes + rows * pc.blocks_per_row * 2u;
            uint code_byte = row * (pc.n_in * bits / 8u) + (col * bits / 8u);
            uint packed = byte_at(slot, code_byte);
            uint code = bits == 4u ? ((packed >> ((col & 1u) * 4u)) & 15u) : packed;
            uint scale_idx = row * pc.blocks_per_row + group;
            float scale = bf16_at(slot, packed_bytes, scale_idx);
            float bias = bf16_at(slot, bias_byte, scale_idx);
            return scale * float(code) + bias;
        }
        // NVFP4 (36 B)
        uint group = i / 16u;
        uint pos = i % 16u;
        uint j = pos % 8u;
        uint q = byte_at(slot, base + 4u + group * 8u + j);
        uint code = pos < 8u ? (q & 15u) : (q >> 4u);
        return nvfp4_scale(byte_at(slot, base + group)) * float(E2M1_DOUBLED[code]);
    }
    if (size == 50u) { // IQ1_S
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint l = pos / 8u;
        uint j = pos % 8u;
        uint qh = wshort(slot, base + 34u + ib * 2u);
        uint idx = byte_at(slot, base + 2u + ib * 4u + l)
                 | (((qh >> (3u * l)) & 7u) << 8u);
        uint g = j < 4u ? (IQ1S_GRID_LO[idx] >> (8u * j)) & 0xffu
                        : (IQ1S_GRID_HI[idx] >> (8u * (j - 4u))) & 0xffu;
        float dl = half_at(slot, base) * (2.0 * float((qh >> 12u) & 7u) + 1.0);
        float delta = (qh & 0x8000u) != 0u ? -0.125 : 0.125;
        return dl * (float(i8v(g)) + delta);
    }
    if (size == 56u) { // IQ1_M
        uint sc0 = wshort(slot, base + 48u);
        uint sc1 = wshort(slot, base + 50u);
        uint sc2 = wshort(slot, base + 52u);
        uint sc3 = wshort(slot, base + 54u);
        uint scale_u16 = (sc0 >> 12u) | ((sc1 >> 8u) & 0x00f0u)
                       | ((sc2 >> 4u) & 0x0f00u) | (sc3 & 0xf000u);
        float d = half_from_u16(scale_u16);

        uint ib = i / 32u;
        uint pos = i % 32u;
        uint group = pos / 8u;
        uint j = pos % 8u;
        uint sc = ib / 2u == 0u ? sc0 : (ib / 2u == 1u ? sc1 : (ib / 2u == 2u ? sc2 : sc3));
        uint ib_off = ib % 2u;
        float dl1 = d * (2.0 * float((sc >> (6u * ib_off)) & 7u) + 1.0);
        float dl2 = d * (2.0 * float((sc >> (6u * ib_off + 3u)) & 7u) + 1.0);
        uint qs_off = ib * 4u;
        uint qh_off = ib * 2u;
        uint qh0 = byte_at(slot, base + 32u + qh_off);
        uint qh1 = byte_at(slot, base + 32u + qh_off + 1u);
        uint qs0 = byte_at(slot, base + qs_off);
        uint qs1 = byte_at(slot, base + qs_off + 1u);
        uint qs2 = byte_at(slot, base + qs_off + 2u);
        uint qs3 = byte_at(slot, base + qs_off + 3u);
        uint idx;
        float delta;
        if (group == 0u) {
            idx = qs0 | ((qh0 << 8u) & 0x700u);
            delta = (qh0 & 0x08u) != 0u ? -0.125 : 0.125;
        } else if (group == 1u) {
            idx = qs1 | ((qh0 << 4u) & 0x700u);
            delta = (qh0 & 0x80u) != 0u ? -0.125 : 0.125;
        } else if (group == 2u) {
            idx = qs2 | ((qh1 << 8u) & 0x700u);
            delta = (qh1 & 0x08u) != 0u ? -0.125 : 0.125;
        } else {
            idx = qs3 | ((qh1 << 4u) & 0x700u);
            delta = (qh1 & 0x80u) != 0u ? -0.125 : 0.125;
        }
        uint g = j < 4u ? (IQ1S_GRID_LO[idx] >> (8u * j)) & 0xffu
                        : (IQ1S_GRID_HI[idx] >> (8u * (j - 4u))) & 0xffu;
        float dl = group < 2u ? dl1 : dl2;
        return dl * (float(i8v(g)) + delta);
    }
    if (size == 82u) { // IQ2_S
        uint ib = i / 32u;
        uint pos = i % 32u;
        uint l = pos / 8u;
        uint j = pos % 8u;
        uint lane = ib * 4u + l;
        uint qh_byte = byte_at(slot, base + 66u + ib);
        uint gidx = byte_at(slot, base + 2u + lane)
                  | ((qh_byte << (8u - 2u * l)) & 0x300u);
        uint g = j < 4u ? (IQ2S_GRID_LO[gidx] >> (8u * j)) & 0xffu
                        : (IQ2S_GRID_HI[gidx] >> (8u * (j - 4u))) & 0xffu;
        uint s = byte_at(slot, base + 34u + lane);
        int sign = ((s >> j) & 1u) == 1u ? -1 : 1;
        uint sc = byte_at(slot, base + 74u + ib);
        uint ls = l < 2u ? (sc & 15u) : (sc >> 4u);
        float dl = half_at(slot, base) * (0.5 + float(ls)) * 0.25;
        return dl * float(i8v(g) * sign);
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
    if (size == 110u) {
        if (pc.reserved[0] == 1u) { // IQ3_S (110 B collides with Q3_K)
            uint ib = i / 32u;
            uint pos = i % 32u;
            uint l = pos / 8u;
            uint j = pos % 8u;
            uint qh_byte = byte_at(slot, base + 66u + ib);
            uint qs_off = ib * 8u;
            uint gidx;
            if (j < 4u) {
                gidx = byte_at(slot, base + 2u + qs_off + 2u * l)
                     | ((qh_byte << (8u - 2u * l)) & 256u);
            } else {
                gidx = byte_at(slot, base + 2u + qs_off + 2u * l + 1u)
                     | ((qh_byte << (7u - 2u * l)) & 256u);
            }
            uint g = (IQ3S_GRID[gidx] >> (8u * (j % 4u))) & 0xffu;
            uint sgn = byte_at(slot, base + 74u + ib * 4u + l);
            int sign = ((sgn >> j) & 1u) == 1u ? -1 : 1;
            uint sc = byte_at(slot, base + 106u + ib / 2u);
            uint ls = (ib % 2u) == 0u ? (sc & 15u) : (sc >> 4u);
            float dl = half_at(slot, base) * (1.0 + 2.0 * float(ls));
            return dl * float(i8v(g) * sign);
        }
        // Q3_K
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
        // Each byte holds one two-bit code per 32-value plane.
        uint q_low = (byte_at(slot, base + 32u + q_off) >> (2u * j)) & 3u;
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

#ifndef WEIGHT_ONLY_LOOKUP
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
    uint width = pc.reserved[1] != 0u
        ? pc.reserved[1]
        : (pc.block_bytes == 2u ? 1u : (pc.block_bytes <= 34u ? 32u : 256u));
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
#endif // WEIGHT_ONLY_LOOKUP
