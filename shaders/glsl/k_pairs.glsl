// A workgroup computes 16 output columns for one or two rows sharing a
// weight matrix. A pair of activation bytes x, y is represented by x + 65536*y
// modulo 2^32. We can take both integer dot products with one multiply-add
// until the low sum no longer fits in signed 16 bits. Eight Q4/Q5 products
// (8*31*128) or four Q6 products (4*32*128) fit. Unpack *before* applying the
// group scale. Floating-point accumulation can use native FMA.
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

shared uint input_pair[256];
#if K_BITS != 6
shared uint sums[64];
shared ivec2 minimum_parts[64];
#endif
#if K_BITS == 4
shared ivec2 main_parts[64];
#else
shared vec2 streams[64];
#endif

uint word(uint slot, uint i) {
    return slot == 0u ? w0.data[i] : (slot == 1u ? w1.data[i] : w2.data[i]);
}

#if K_BITS == 6
// Alternating 210-byte blocks start halfway into a 32-bit word.
uint window(uint slot, uint i, bool misaligned) {
    uint lo = word(slot, i);
    return misaligned ? (lo >> 16u) | (word(slot, i + 1u) << 16u) : lo;
}
#endif

uvec2 load_pair(uvec2 offsets, uint relative, bool paired) {
    return uvec2(arena.data[offsets.x + relative],
                 paired ? arena.data[offsets.y + relative] : 0u);
}

ivec2 unpack_pair(uint pair) {
    // The half-range bias cancels a borrow from a negative low sum.
    return ivec2(bitfieldExtract(int(pair), 0, 16), int(pair + 0x8000u) >> 16);
}

uint dot_pair(uint w, uint offset) {
    uint acc = 0u;
    for (int k = 0; k < 4; ++k) {
        uint code = bitfieldExtract(w, 8 * k, 8);
#if K_BITS == 6
        code -= 32u;
#endif
        acc += code * input_pair[4u * offset + k];
    }
    return acc;
}

void main() {
    uint item = gl_WorkGroupID.z / pc.groups;
    uint slot = gl_WorkGroupID.z % pc.groups;
    bool routed = pc.experts != 0u;
    uint mate;
    if (routed) {
        mate = pc.grouped != 0u ? arena.data[pc.pairs + item] : item;
        // Followers and any out-of-range table entries skip the whole group.
        if (mate >= pc.tokens * pc.used) return;
    } else {
        item *= 2u;
        mate = min(item + 1u, pc.tokens - 1u);
    }
    bool paired = mate != item;
    uint expert = routed ? min(arena.data[pc.ids + item], pc.experts - 1u) : 0u;
    uvec2 inputs = uvec2(item, mate);
    if (routed && pc.layout_tag == 0xffffffffu) inputs /= pc.used;
    uint invocation = gl_LocalInvocationID.x;
    uint lane = invocation & 3u;
    uint column = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * 16u
        + invocation / 4u;
    uint rows = slot == 0u ? pc.rows0 : (slot == 1u ? pc.rows1 : pc.rows2);
    bool valid = column < rows;
    uint row = (valid ? column : 0u) + expert * rows;
    vec2 total = vec2(0);
#if K_BITS == 5
    vec2 correction = vec2(0);
#endif
    for (uint b = 0u; b < pc.blocks; ++b) {
        uvec2 q8 = pc.q8_word + inputs * pc.q8_stride + b * 64u;
        vec2 scale = uintBitsToFloat(load_pair(
            pc.scales_word + inputs * pc.scales_stride, b, paired));
        ivec2 x = ivec2(load_pair(q8, invocation, paired));
        uint subsum = 0u;
        for (int k = 0; k < 4; ++k) {
            ivec2 q = bitfieldExtract(x, 8 * k, 8);
            uint packet = uint(q.x) + (uint(q.y) << 16u);
            input_pair[4u * invocation + k] = packet;
            subsum += packet;
        }
#if K_BITS != 6
        sums[invocation] = subsum;
#endif
        barrier();
        uint block = row * pc.blocks + b;
        ivec2 main_sum = ivec2(0);
#if K_BITS == 6
        uint base = (block * 210u) >> 2u;
        bool odd = (block & 1u) != 0u;
        float d = unpackHalf2x16(word(slot, base + 52u))[block & 1u];
        for (uint section = 0u; section < 2u; ++section) {
            uint s0 = window(slot, base + 48u + 2u * section, odd);
            uint s1 = window(slot, base + 49u + 2u * section, odd);
            for (uint half_group = 0u; half_group < 2u; ++half_group) {
                uint t = 4u * half_group + lane;
                uint high = window(slot, base + 32u + 8u * section + t, odd);
                for (uint parity = 0u; parity < 2u; ++parity) {
                    uint low = window(slot, base + 16u * section + 8u * parity + t, odd);
                    int shift = int(8u * (parity * 2u + half_group));
                    uint index = 32u * section + 8u * parity + t;
                    uint lo = (low & 0x0f0f0f0fu) | (((high >> (2u * parity)) & 0x03030303u) << 4u);
                    uint hi = ((low >> 4u) & 0x0f0f0f0fu) | (((high >> (4u + 2u * parity)) & 0x03030303u) << 4u);
                    main_sum += bitfieldExtract(int(s0), shift, 8) * unpack_pair(dot_pair(lo, index));
                    main_sum += bitfieldExtract(int(s1), shift, 8) * unpack_pair(dot_pair(hi, index + 16u));
                }
            }
        }
        total = fma(d * scale, vec2(main_sum), total);
#else
#if K_BITS == 4
        uint base = block * 36u;
        uint codes = base + 4u;
#else
        uint base = block * 44u;
        uint codes = base + 12u;
        uint high = word(slot, base + 4u + lane);
        uint high2 = word(slot, base + 8u + lane);
#endif
        vec2 factors = unpackHalf2x16(word(slot, base));
        uint s = word(slot, base + 1u);
        uint m = word(slot, base + 2u);
        uint ext = word(slot, base + 3u);
        ivec2 minimum = ivec2(0);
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
#if K_BITS == 5
            lo |= ((high >> (2u * p)) & 0x01010101u) << 4u;
            hi |= ((high >> (2u * p + 1u)) & 0x01010101u) << 4u;
            lo2 |= ((high2 >> (2u * p)) & 0x01010101u) << 4u;
            hi2 |= ((high2 >> (2u * p + 1u)) & 0x01010101u) << 4u;
#endif
            uint a = 16u * p + lane;
            uint b1 = a + 8u;
            main_sum += int((scales >> shift) & 63u) * unpack_pair(dot_pair(lo, a) + dot_pair(lo2, a + 4u))
                + int((scales >> (shift + 8u)) & 63u) * unpack_pair(dot_pair(hi, b1) + dot_pair(hi2, b1 + 4u));
            minimum += int((mins >> shift) & 63u) * unpack_pair(sums[a] + sums[a + 4u])
                + int((mins >> (shift + 8u)) & 63u) * unpack_pair(sums[b1] + sums[b1 + 4u]);
        }
        minimum_parts[invocation] = minimum;
#if K_BITS == 4
        main_parts[invocation] = main_sum;
#else
        total = fma(factors.x * scale, vec2(main_sum), total);
#endif
        barrier();
        if (lane == 0u) {
            for (uint i = 1u; i < 4u; ++i) {
                minimum += minimum_parts[invocation + i];
#if K_BITS == 4
                main_sum += main_parts[invocation + i];
#endif
            }
#if K_BITS == 4
        // The per-slot kernel's order, to the last rounding: the factor is
        // rounded, the product with the integer sum is rounded, and only
        // then is it added to the total.  A fused multiply-add would fold
        // the last two steps into one rounding, and the device's numbers
        // would stop being the CPU's (TODO-114).
        precise vec2 minimum_factor = -factors.y * scale;
        precise vec2 minimum_term = minimum_factor * vec2(minimum);
        total = total + minimum_term;
        precise vec2 factor = factors.x * scale;
        precise vec2 main_term = factor * vec2(main_sum);
        total = total + main_term;
#else
        precise vec2 minimum_factor = -factors.y * scale;
        precise vec2 minimum_term = minimum_factor * vec2(minimum);
        correction = correction + minimum_term;
#endif
        }
#endif
        barrier();
    }
#if K_BITS != 4
    streams[invocation] = total;
    barrier();
#endif
    if (lane != 0u || !valid) return;
#if K_BITS != 4
    total = (total + streams[invocation + 1u])
          + (streams[invocation + 2u] + streams[invocation + 3u]);
#if K_BITS == 5
    total += correction;
#endif
#endif
    uint dest = (slot == 0u ? pc.output0 : (slot == 1u ? pc.output1 : pc.output2)) + column;
    uint stride = routed ? rows : (slot == 0u ? pc.stride0 : (slot == 1u ? pc.stride1 : pc.stride2));
    arena.data[dest + item * stride] = floatBitsToUint(total.x);
    if (paired) arena.data[dest + mate * stride] = floatBitsToUint(total.y);
}
