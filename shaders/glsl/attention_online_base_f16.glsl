// The narrow online attention kernel with the queries staged as F16.
//
// It is the same kernel as `attention_online_base.glsl`, with one difference:
// the queries are staged as F16 instead of F32, which halves the workgroup
// memory they take. That memory is what decides how many queries a
// workgroup owns, and a workgroup that owns more queries reads the keys and
// the values fewer times -- the attention is bandwidth bound.
//
// The numbers are not the same ones the F32 staging gives: the queries are
// rounded to F16. The kernel is therefore its own pipeline, and only the
// models that accept that rounding use it.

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
// The queries are staged as F16: half the workgroup memory per query,
// which is what lets a workgroup hold more queries and read the keys and
// the values fewer times. The wide path stays the reference.
shared uvec4 query_stage[GROUP][16];
shared vec4 stage[1032];
shared vec4 scores[GROUP][8];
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
    for (uint i = lane; i < QUERIES * 16u; i += 32u) {
        uint row = query_base + i / 16u;
        uint d8 = i % 16u;
        uvec4 packed = uvec4(0u);
        if (row < pc.queries) {
            for (uint j = 0u; j < 4u; j++) {
                uint d = d8 * 8u + j * 2u;
                vec2 pair = vec2(0.0);
                for (uint k = 0u; k < 2u; k++) {
                    if (d + k < pc.dim) {
                        float value = uintBitsToFloat(
                            arena.data[pc.q_word + row * pc.q_stride + head * pc.dim + d + k]);
                        if (pc.round_f16 != 0u) value = round_f16_rte(value);
                        pair[k] = value;
                    }
                }
                packed[j] = packHalf2x16(pair);
            }
        }
        query_stage[slice + i / 16u][d8] = packed;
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
        // A thread takes four consecutive dimensions of one key, so the
        // lanes walk a key's row in order and the loop is the same shape as
        // the value staging.
        for (uint i = tid; i < 1024u; i += LOCAL) {
            uint key_local = i / 32u;
            uint d4 = (i % 32u) * 4u;
            uint key = start + key_local;
            uint kg = key_local / 4u;
            uint c = key_local % 4u;
            for (uint j = 0u; j < 4u; j++) {
                uint d = d4 + j;
                float key_value = 0.0;
                if (key < key_end && d < pc.dim) {
                    uint element = (key * pc.kv_heads + kv_head) * pc.dim + d;
                    key_value = pc.kv_is_f16 != 0u
                        ? f16_half(arena.data[pc.k_word + element / 2u], element)
                        : uintBitsToFloat(arena.data[pc.k_word + element]);
                    if (pc.round_f16 != 0u && pc.kv_is_f16 == 0u) {
                        key_value = round_f16_rte(key_value);
                    }
                }
                stage[kg * 129u + d][c] = key_value;
            }
        }
        barrier();
        vec4 score[QUERIES / 4u];
        for (uint q = 0u; q < QUERIES / 4u; q++) score[q] = vec4(0.0);
        uint query_first = slice + (lane / 8u) * (QUERIES / 4u);
        uint d4 = 0u;
        for (; d4 < pc.dim / 4u; d4++) {
            vec4 query_value[QUERIES / 4u];
            [[unroll]] for (uint q = 0u; q < QUERIES / 4u; q++) {
                uvec4 packed = query_stage[query_first + q][d4 / 2u];
                uvec2 pair = (d4 % 2u) == 0u ? packed.xy : packed.zw;
                query_value[q] = vec4(unpackHalf2x16(pair.x), unpackHalf2x16(pair.y));
            }
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                vec4 key = stage[(lane % 8u) * 129u + d4 * 4u + j];
                [[unroll]] for (uint q = 0u; q < QUERIES / 4u; q++) {
                    score[q] = fma(vec4(query_value[q][j]), key, score[q]);
                }
            }
        }
        for (uint d = d4 * 4u; d < pc.dim; d++) {
            vec4 key = stage[(lane % 8u) * 129u + d];
            [[unroll]] for (uint q = 0u; q < QUERIES / 4u; q++) {
                uvec4 packed = query_stage[query_first + q][d / 8u];
                uint half_index = (d % 8u) / 2u;
                vec2 pair = unpackHalf2x16(
                    half_index < 2u ? (half_index == 0u ? packed.x : packed.y)
                                    : (half_index == 2u ? packed.z : packed.w));
                score[q] = fma(vec4(pair[d % 2u]), key, score[q]);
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
            scores[slice + query][key / 4u][key % 4u] =
                visible ? score[q][d] * pc.scale : -3.402823466e38;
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
                next_max = max(next_max, scores[slice + lane][k / 4u][k % 4u]);
            }
            float old_scale = exp(maximum[slice + lane] - next_max);
            // A new maximum rescales the sum that is already there, and the
            // low part with it.
            float sum = normalizer[slice + lane] * old_scale;
            float low = correction[slice + lane] * old_scale;
            for (uint k = 0u; k < live; k++) {
                float entry = scores[slice + lane][k / 4u][k % 4u];
                float p = entry == -3.402823466e38 ? 0.0 : exp(entry - next_max);
                scores[slice + lane][k / 4u][k % 4u] = p;
                add_pair(sum, low, p);
            }
            maximum[slice + lane] = next_max;
            normalizer[slice + lane] = sum;
            correction[slice + lane] = low;
            rescale[slice + lane] = old_scale;
        }
        barrier();
        for (uint q = 0u; q < QUERIES; q++) output_value[q] *= rescale[slice + q];
        uint full_quads = live / 4u;
        for (uint k4 = 0u; k4 < full_quads; k4++) {
            vec4 probability[QUERIES];
            [[unroll]] for (uint q = 0u; q < QUERIES; q++) {
                probability[q] = scores[slice + q][k4];
            }
            [[unroll]] for (uint j = 0u; j < 4u; j++) {
                vec4 value = stage[(k4 * 4u + j) * 32u + lane];
                [[unroll]] for (uint q = 0u; q < QUERIES; q++) {
                    output_value[q] = fma(vec4(probability[q][j]), value, output_value[q]);
                }
            }
        }
        for (uint k = full_quads * 4u; k < live; k++) {
            vec4 value = stage[k * 32u + lane];
            [[unroll]] for (uint q = 0u; q < QUERIES; q++) {
                output_value[q] = fma(vec4(scores[slice + q][k / 4u][k % 4u]), value, output_value[q]);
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
