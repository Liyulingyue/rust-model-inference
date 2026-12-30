// Four dense Q4_K rows reuse one set of activation codes per output column.
// This path retains the original fused accumulation; the paired kernel keeps
// the upstream per-operation rounding order in k_pairs.glsl.
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(std430, binding = 1) readonly buffer W0 { uint data[]; } w0;
layout(std430, binding = 2) readonly buffer W1 { uint data[]; } w1;
layout(std430, binding = 3) readonly buffer W2 { uint data[]; } w2;
layout(push_constant) uniform PC {
    uint q8_word; uint scales_word; uint n_in; uint blocks;
    uint output0; uint rows0; uint stride0;
    uint output1; uint rows1; uint stride1;
    uint output2; uint rows2; uint stride2;
    uint groups; uint pairs; uint input_stride;
    uint q8_stride; uint scales_stride; uint grouped;
    uint q8k_stride; uint q8k_scales_stride; uint tokens;
    uint experts; uint ids; uint used; uint layout_tag;
} pc;

shared uvec2 input_pair[256];
shared uvec2 sums[64];
shared ivec4 minimum_parts[64];
shared ivec4 main_parts[64];

uint word(uint slot, uint i) {
    return slot == 0u ? w0.data[i] : (slot == 1u ? w1.data[i] : w2.data[i]);
}

uvec4 load_pair(uvec4 offsets, uint relative) {
    return uvec4(arena.data[offsets.x + relative], arena.data[offsets.y + relative],
                 arena.data[offsets.z + relative], arena.data[offsets.w + relative]);
}

ivec4 unpack_pair(uvec2 pair) {
    return ivec4(bitfieldExtract(ivec2(pair), 0, 16), ivec2(pair + 0x8000u) >> 16).xzyw;
}

uvec2 dot_pair(uint w, uint offset) {
    uvec2 acc = uvec2(0u);
    for (int k = 0; k < 4; ++k) {
        uint code = bitfieldExtract(w, 8 * k, 8);
        acc += code * input_pair[4u * offset + k];
    }
    return acc;
}

void main() {
    uint item = gl_WorkGroupID.z / pc.groups;
    uint slot = gl_WorkGroupID.z % pc.groups;
    item *= 4u;
    uvec4 inputs = min(item + uvec4(0u, 1u, 2u, 3u), uvec4(pc.tokens - 1u));
    uint invocation = gl_LocalInvocationID.x;
    uint lane = invocation & 3u;
    uint column = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * 16u
        + invocation / 4u;
    uint rows = slot == 0u ? pc.rows0 : (slot == 1u ? pc.rows1 : pc.rows2);
    // K and V can be narrower than Q. Only skip whole groups before barriers.
    if ((column & ~15u) >= rows) return;
    bool valid = column < rows;
    uint row = valid ? column : 0u;
    vec4 total = vec4(0);
    for (uint b = 0u; b < pc.blocks; ++b) {
        uvec4 q8 = pc.q8_word + inputs * pc.q8_stride + b * 64u;
        vec4 scale = uintBitsToFloat(load_pair(
            pc.scales_word + inputs * pc.scales_stride, b));
        ivec4 x = ivec4(load_pair(q8, invocation));
        uvec2 subsum = uvec2(0u);
        for (int k = 0; k < 4; ++k) {
            ivec4 q = bitfieldExtract(x, 8 * k, 8);
            uvec2 packet = uvec2(q.xz) + (uvec2(q.yw) << 16u);
            input_pair[4u * invocation + k] = packet;
            subsum += packet;
        }
        sums[invocation] = subsum;
        barrier();
        uint block = row * pc.blocks + b;
        ivec4 main_sum = ivec4(0);
        uint base = block * 36u;
        uint codes = base + 4u;
        vec2 factors = unpackHalf2x16(word(slot, base));
        uint s = word(slot, base + 1u);
        uint m = word(slot, base + 2u);
        uint ext = word(slot, base + 3u);
        ivec4 minimum = ivec4(0);
        for (uint p = 0u; p < 4u; ++p) {
            uint shift = 16u * (p & 1u);
            uint scales = p < 2u ? s & 0x3f3f3f3fu
                : (ext & 0x0f0f0f0fu) | ((s >> 2u) & 0x30303030u);
            uint mins = p < 2u ? m & 0x3f3f3f3fu
                : ((ext >> 4u) & 0x0f0f0f0fu) | ((m >> 2u) & 0x30303030u);
            uint packed = word(slot, codes + 8u * p + lane);
            uint packed2 = word(slot, codes + 8u * p + lane + 4u);
            uint lo = packed & 0x0f0f0f0fu;
            uint hi = (packed >> 4u) & 0x0f0f0f0fu;
            uint lo2 = packed2 & 0x0f0f0f0fu;
            uint hi2 = (packed2 >> 4u) & 0x0f0f0f0fu;
            uint a = 16u * p + lane;
            uint b1 = a + 8u;
            main_sum += int((scales >> shift) & 63u)
                    * unpack_pair(dot_pair(lo, a) + dot_pair(lo2, a + 4u))
                + int((scales >> (shift + 8u)) & 63u)
                    * unpack_pair(dot_pair(hi, b1) + dot_pair(hi2, b1 + 4u));
            minimum += int((mins >> shift) & 63u)
                    * unpack_pair(sums[a] + sums[a + 4u])
                + int((mins >> (shift + 8u)) & 63u)
                    * unpack_pair(sums[b1] + sums[b1 + 4u]);
        }
        minimum_parts[invocation] = minimum;
        main_parts[invocation] = main_sum;
        barrier();
        if (lane == 0u) {
            for (uint i = 1u; i < 4u; ++i) {
                minimum += minimum_parts[invocation + i];
                main_sum += main_parts[invocation + i];
            }
            total = fma(-factors.y * scale, vec4(minimum), total);
            total = fma(factors.x * scale, vec4(main_sum), total);
        }
        barrier();
    }
    if (lane != 0u || !valid) return;
    uint dest = (slot == 0u ? pc.output0 : (slot == 1u ? pc.output1 : pc.output2)) + column;
    uint stride = slot == 0u ? pc.stride0 : (slot == 1u ? pc.stride1 : pc.stride2);
    for (uint i = 0u; i < 4u && item + i < pc.tokens; ++i)
        arena.data[dest + (item + i) * stride] = floatBitsToUint(total[i]);
}
