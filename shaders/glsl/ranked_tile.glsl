// Sort a shared power-of-two tile in the order defined by better(). Each
// invocation owns disjoint comparator pairs until the next workgroup barrier.
shared uint indices[RANKED_CAPACITY];
shared float values[RANKED_CAPACITY];

void sort_ranked_tile() {
    barrier();
    for (uint width = 2u; width <= RANKED_CAPACITY; width *= 2u) {
        for (uint stride = width >> 1u; stride != 0u; stride >>= 1u) {
            for (uint i = gl_LocalInvocationIndex; i < RANKED_CAPACITY / 2u;
                 i += gl_WorkGroupSize.x) {
                uint a = 2u * i - (i & (stride - 1u));
                uint b = a + stride;
                uint ia = indices[a], ib = indices[b];
                float x = values[a], y = values[b];
                if (better(ib, y, ia, x) == ((a & width) == 0u)) {
                    indices[a] = ib; indices[b] = ia;
                    values[a] = y; values[b] = x;
                }
            }
            barrier();
        }
    }
}
