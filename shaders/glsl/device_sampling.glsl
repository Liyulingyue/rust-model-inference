// The candidate scores are immutable once the initial pass finishes. The
// sorted path truncates each merge to the requested K, so the same two
// vocabulary-sized buffers serve every level of the merge tree.
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(push_constant) uniform Params {
    uint raw; uint scores; uint ids; uint dest;
    uint factors; uint status; uint vocab; uint limit;
    uint mode; float temperature; float top_p; float draw;
    uint penalty; uint last; float factor; uint width;
} pc;
const uint NONE = 0xffffffffu;
const uint GREEDY = 0u;
const uint SORTED = 2u;

float score(uint id) {
    return uintBitsToFloat(arena.data[pc.scores + id]);
}

// Greedy uses strict > and the first ID. Ranked candidates use total_cmp
// (including positive before negative zero), then the smaller ID.
bool better(uint a, float x, uint b, float y) {
    if (a == NONE) return false;
    if (b == NONE) return true;
    if (x != y) return x > y;
    if (pc.mode == SORTED && floatBitsToUint(x) != floatBitsToUint(y))
        return floatBitsToUint(x) < floatBitsToUint(y);
    return a < b;
}
