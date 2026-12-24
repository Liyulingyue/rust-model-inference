// The narrow online attention kernel: each warp owns a handful of queries and
// the warps of a workgroup share one staged copy of the keys and values.
//
// The keys and the values are the only thing that comes from memory, and a
// warp that owns sixteen queries reads the whole key and value history once.
// Giving a workgroup more warps therefore divides the traffic by the number
// of warps without touching the arithmetic: every warp computes the same
// values for its own queries as it would on its own.
//
// `ONLINE_WARPS` and `ONLINE_QUERIES` are set by the entry point, because
// they are compile-time constants in both the shader and the dispatch.

layout(local_size_x = 32 * ONLINE_WARPS) in;
layout(std430, binding = 0) buffer Arena { uint data[]; } arena;
layout(push_constant) uniform PC {
    uint q_word; uint k_word; uint v_word; uint output_word;
    uint queries; uint keys; uint q_heads; uint kv_heads; uint dim;
    float scale; uint causal;
    // `window == 0` is full attention. Otherwise a query only sees keys whose
    // `window x window` block of the `grid`-wide patch grid matches its own,
    // which is the vit_merger's block-diagonal mask.
    uint window; uint grid;
    /// Stride of one query row in the Q source. The DiT keeps Q interleaved
    /// with K and V in one projection, so its rows are further apart than
    /// `q_heads * dim`.
    uint q_stride;
    /// Nonzero when the query and key values are rounded to F16 before the
    /// dot product. The CPU path does that, so a device path that claims to
    /// match it has to.
    uint round_f16;
    /// Nonzero when the K and V caches hold F16 values packed two per word.
    uint kv_is_f16;
    /// The token-distance band: a query sees the keys within `band` tokens of
    /// it, in both directions. `0` is no band, and the mask is then the
    /// `window x window` block of the patch grid above.
    ///
    /// The offset is fixed so every kernel that shares this push array reads
    /// the band from the same word: the wide kernel leaves the words between
    /// the grid and the band empty.
    layout(offset = 64) uint band;
} pc;
const uint WARPS = uint(ONLINE_WARPS);
const uint QUERIES = uint(ONLINE_QUERIES);
const uint LOCAL = 32u * WARPS;
/// The queries a warp owns; the workgroup owns `WARPS * QUERIES` of them.
const uint GROUP = WARPS * QUERIES;
shared float query_stage[GROUP][128];
shared vec4 stage[1024];
shared float scores[GROUP][32];
shared float maximum[GROUP];
shared float normalizer[GROUP];
/// The low part of the denominator's compensated sum.
shared float correction[GROUP];
shared float rescale[GROUP];
/// Add a value to a compensated sum.
///
/// The same pair the two-pass softmax keeps: `high` is the sum and `low` the
/// part of it that a single addition would lose. The CPU path sums the
/// denominator in F64, and this is the closest an F32 shader gets.
void add_pair(inout float high, inout float low, float value) {
    precise float sum = high + value;
    precise float value_virtual = sum - high;
    precise float error = (high - (sum - value_virtual)) + (value - value_virtual) + low;
    high = sum + error;
    low = error - (high - sum);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint warp = tid / 32u;
    uint lane = tid % 32u;
    /// The slice of the shared state that belongs to this warp.
    uint slice = warp * QUERIES;
    uint query_base = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * GROUP
        + slice;
    /// The first query of the workgroup. The warps of a workgroup share one
    /// staged copy of the keys, so the keys a workgroup reads are the union
    /// of the bands of its queries.
    uint group_base = (gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x) * GROUP;
    /// The keys a banded workgroup reads. The keys outside the range are
    /// invisible to every query of the workgroup, so the softmax does not
    /// see them either.
    uint key_begin = pc.band == 0u ? 0u : (group_base > pc.band ? group_base - pc.band : 0u);
    uint key_end = pc.band == 0u ? pc.keys : min(pc.keys, group_base + GROUP + pc.band);
    uint head = gl_WorkGroupID.z;
    uint kv_head = head / (pc.q_heads / pc.kv_heads);
    for (uint i = lane; i < QUERIES * 128u; i += 32u) {
        uint row = query_base + i / 128u;
        uint d = i % 128u;
        float query_value = 0.0;
        if (row < pc.queries && d < pc.dim) {
            query_value =
                uintBitsToFloat(arena.data[pc.q_word + row * pc.q_stride + head * pc.dim + d]);
            if (pc.round_f16 != 0u) query_value = round_f16_rte(query_value);
        }
        query_stage[slice + i / 128u][d] = query_value;
    }
    if (lane < QUERIES) {
        maximum[slice + lane] = -3.402823466e38;
        normalizer[slice + lane] = 0.0;
        correction[slice + lane] = 0.0;
    }
    vec4 output_value[QUERIES];
    for (uint q = 0u; q < QUERIES; q++) output_value[q] = vec4(0.0);
    barrier();
    for (uint start = key_begin; start < key_end; start += 32u) {
        uint live = min(32u, key_end - start);
        for (uint i = tid; i < 1024u; i += LOCAL) {
            uint d = i / 8u;
            uint key = start + (i % 8u) * 4u;
            vec4 value = vec4(0.0);
            for (uint j = 0u; j < 4u; j++) {
                if (key + j < key_end && d < pc.dim) {
                    uint element = ((key + j) * pc.kv_heads + kv_head) * pc.dim + d;
                    float key_value = pc.kv_is_f16 != 0u
                        ? f16_half(arena.data[pc.k_word + element / 2u], element)
                        : uintBitsToFloat(arena.data[pc.k_word + element]);
                    // A packed cache already holds the rounded value, so the
                    // rounding is only needed on the F32 path.
                    if (pc.round_f16 != 0u && pc.kv_is_f16 == 0u) {
                        key_value = round_f16_rte(key_value);
                    }
                    value[j] = key_value;
                }
            }
            stage[i] = value;
        }
        barrier();
        vec4 score[QUERIES / 4u];
        for (uint q = 0u; q < QUERIES / 4u; q++) score[q] = vec4(0.0);
        for (uint d = 0u; d < pc.dim; d++) {
            vec4 key = stage[d * 8u + lane % 8u];
            [[unroll]] for (uint q = 0u; q < QUERIES / 4u; q++) {
                score[q] = fma(vec4(query_stage[slice + (lane / 8u) * (QUERIES / 4u) + q][d]), key, score[q]);
            }
        }
        for (uint q = 0u; q < QUERIES / 4u; q++) for (uint d = 0u; d < 4u; d++) {
            uint query = lane / 8u * (QUERIES / 4u) + q;
            uint key = lane % 8u * 4u + d;
            uint query_row = query_base + query;
            uint key_row = start + key;
            bool in_window = pc.window == 0u
                || ((query_row / pc.grid) / pc.window == (key_row / pc.grid) / pc.window
                    && ((query_row % pc.grid) / pc.window == (key_row % pc.grid) / pc.window));
            bool in_band = pc.band == 0u
                || (query_row > key_row ? query_row - key_row : key_row - query_row) <= pc.band;
            bool visible = key < live && query_row < pc.queries
                && (pc.causal == 0u || key_row <= query_row + pc.keys - pc.queries)
                && (pc.band != 0u ? in_band : in_window);
            scores[slice + query][key] = visible ? score[q][d] * pc.scale : -3.402823466e38;
        }
        barrier();
        // The values are staged while the softmax runs: the staging writes
        // the staged keys and values and the softmax reads and writes the
        // scores, so they touch nothing in common and one barrier covers
        // both.
        for (uint i = tid; i < 1024u; i += LOCAL) {
            uint key = start + i / 32u;
            uint d = (i % 32u) * 4u;
            vec4 value = vec4(0.0);
            for (uint j = 0u; j < 4u; j++) {
                if (key < key_end && d + j < pc.dim) {
                    uint element = (key * pc.kv_heads + kv_head) * pc.dim + d + j;
                    value[j] = pc.kv_is_f16 != 0u
                        ? f16_half(arena.data[pc.v_word + element / 2u], element)
                        : uintBitsToFloat(arena.data[pc.v_word + element]);
                }
            }
            stage[i] = value;
        }
        if (lane < QUERIES) {
            float next_max = maximum[slice + lane];
            for (uint k = 0u; k < live; k++) {
                next_max = max(next_max, scores[slice + lane][k]);
            }
            float old_scale = exp(maximum[slice + lane] - next_max);
            // A new maximum rescales the sum that is already there, and the
            // low part with it.
            float sum = normalizer[slice + lane] * old_scale;
            float low = correction[slice + lane] * old_scale;
            for (uint k = 0u; k < live; k++) {
                float p = scores[slice + lane][k] == -3.402823466e38
                    ? 0.0
                    : exp(scores[slice + lane][k] - next_max);
                scores[slice + lane][k] = p;
                add_pair(sum, low, p);
            }
            maximum[slice + lane] = next_max;
            normalizer[slice + lane] = sum;
            correction[slice + lane] = low;
            rescale[slice + lane] = old_scale;
        }
        barrier();
        for (uint q = 0u; q < QUERIES; q++) output_value[q] *= rescale[slice + q];
        for (uint k = 0u; k < live; k++) {
            vec4 value = stage[k * 32u + lane];
            [[unroll]] for (uint q = 0u; q < QUERIES; q++) {
                output_value[q] = fma(vec4(scores[slice + q][k]), value, output_value[q]);
            }
        }
        barrier();
    }
    for (uint q = 0u; q < QUERIES; q++) {
        if (query_base + q < pc.queries) {
            for (uint d = 0u; d < 4u; d++) {
                uint dimension = lane * 4u + d;
                if (dimension < pc.dim) arena.data[pc.output_word + ((query_base + q) * pc.q_heads + head) * pc.dim + dimension]
                    = floatBitsToUint(output_value[q][d] * (1.0 / normalizer[slice + q]));
            }
        }
    }
}
