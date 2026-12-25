// Shared VoxLock LSTM recurrence kernel.  The including .comp sets
// VOXLOCK_B_TILE to 4 (band LSTM, small batch) or 8 (band-communication
// LSTM, long batch); weights are FP16 and accumulation stays FP32.
//
// The state is held as vec4 tiles so one 128-bit shared load feeds four
// sequences; scalar shared loads dominated the previous kernel.

#ifndef VOXLOCK_B_TILE
#define VOXLOCK_B_TILE 4
#endif

layout(local_size_x = 256) in;

layout(std430, binding = 0) buffer Arena { float data[]; } arena;
layout(std430, binding = 1) readonly buffer W { uint data[]; } w;
layout(std430, binding = 2) readonly buffer R { uint data[]; } r;
layout(std430, binding = 3) readonly buffer B { float data[]; } bias;

layout(push_constant) uniform PC {
    uint x_word;
    uint h_word;
    uint c_word;
    uint y_word;
    uint batch;
    uint steps;
    uint directions;
    uint w_dir_stride;
    uint r_dir_stride;
    uint b_dir_stride;
    uint state_stride;
    uint y_stride;
    uint reset;
    uint store_state;
} pc;

const uint HIDDEN = 256u;
const uint INPUT = 128u;
const uint GATES = 1024u;
const uint B_TILE = VOXLOCK_B_TILE;

#if VOXLOCK_B_TILE == 8
shared vec4 h_shared[HIDDEN][2];
shared vec4 x_shared[INPUT][2];
#else
shared vec4 h_shared[HIDDEN];
shared vec4 x_shared[INPUT];
#endif

vec4 load_w4(uint index) {
    uint word = index >> 1;
    vec2 low = unpackHalf2x16(w.data[word]);
    vec2 high = unpackHalf2x16(w.data[word + 1u]);
    return vec4(low.x, low.y, high.x, high.y);
}

vec4 load_r4(uint index) {
    uint word = index >> 1;
    vec2 low = unpackHalf2x16(r.data[word]);
    vec2 high = unpackHalf2x16(r.data[word + 1u]);
    return vec4(low.x, low.y, high.x, high.y);
}

vec4 exp_approx4(vec4 x) {
    vec4 magic = vec4(uintBitsToFloat(0x4b400000u));
    vec4 z = fma(x, vec4(uintBitsToFloat(0x3fb8aa3bu)), magic);
    vec4 n = z - magic;
    vec4 b = fma(-n, vec4(uintBitsToFloat(0x35bfbe8eu)),
        fma(-n, vec4(uintBitsToFloat(0x3f317200u)), x));
    vec4 k = uintBitsToFloat(
        (floatBitsToUint(z) << uvec4(23u)) + uvec4(0x3f800000u)
    );
    vec4 b2 = b * b;
    vec4 low = fma(vec4(uintBitsToFloat(0x3e2aaf33u)), b,
        vec4(uintBitsToFloat(0x3efffedbu)));
    vec4 high = fma(vec4(uintBitsToFloat(0x3c072010u)), b,
        vec4(uintBitsToFloat(0x3d2b9f17u)));
    vec4 j = fma(b2, fma(b2, high, low),
        vec4(uintBitsToFloat(0x3f7ffff6u)) * b);
    return fma(k, j, k);
}

vec4 sigmoid4(vec4 x) {
    return 1.0 / (
        1.0 + exp_approx4(-clamp(x, vec4(-20.0), vec4(20.0)))
    );
}

vec4 tanh_approx4(vec4 x) {
    vec4 value = clamp(x, vec4(-10.0), vec4(10.0));
    vec4 e = exp_approx4(2.0 * value);
    return (e - 1.0) / (e + 1.0);
}

#define LOAD_H(B) \
    ((batch_start + (B) < pc.batch && pc.reset == 0u) \
        ? arena.data[pc.h_word + (batch_start + (B)) * pc.state_stride \
            + direction * HIDDEN + unit] \
        : 0.0)

#define LOAD_C(B) \
    ((batch_start + (B) < pc.batch && pc.reset == 0u) \
        ? arena.data[pc.c_word + (batch_start + (B)) * pc.state_stride \
            + direction * HIDDEN + unit] \
        : 0.0)

#define LOAD_X(B) \
    ((batch_start + (B) < pc.batch) \
        ? arena.data[pc.x_word + ((batch_start + (B)) * pc.steps + time) * INPUT + unit] \
        : 0.0)

#define STORE_Y(B, HV) \
    { \
        uint sequence = batch_start + (B); \
        if (sequence < pc.batch) { \
            arena.data[pc.y_word + (sequence * pc.steps + time) * pc.y_stride \
                + direction * HIDDEN + unit] = HV; \
        } \
    }

#define STORE_STATE(B, HV, CV) \
    { \
        uint sequence = batch_start + (B); \
        if (sequence < pc.batch) { \
            uint state = sequence * pc.state_stride + direction * HIDDEN + unit; \
            arena.data[pc.h_word + state] = HV; \
            arena.data[pc.c_word + state] = CV; \
        } \
    }

void main() {
    uint unit = gl_LocalInvocationID.x;
    uint direction = gl_WorkGroupID.y;
    uint batch_start = gl_WorkGroupID.x * B_TILE;

    vec4 current_c0 = vec4(
        LOAD_C(0u), LOAD_C(1u), LOAD_C(2u), LOAD_C(3u)
    );
#if VOXLOCK_B_TILE == 8
    vec4 current_c1 = vec4(
        LOAD_C(4u), LOAD_C(5u), LOAD_C(6u), LOAD_C(7u)
    );
    h_shared[unit][0] = vec4(
        LOAD_H(0u), LOAD_H(1u), LOAD_H(2u), LOAD_H(3u)
    );
    h_shared[unit][1] = vec4(
        LOAD_H(4u), LOAD_H(5u), LOAD_H(6u), LOAD_H(7u)
    );
#else
    h_shared[unit] = vec4(
        LOAD_H(0u), LOAD_H(1u), LOAD_H(2u), LOAD_H(3u)
    );
#endif
    barrier();

    uint w_direction = direction * pc.w_dir_stride;
    uint r_direction = direction * pc.r_dir_stride;
    uint b_direction = direction * pc.b_dir_stride;
    for (uint step = 0u; step < pc.steps; ++step) {
        uint time = direction == 0u ? step : pc.steps - 1u - step;
        if (unit < INPUT) {
#if VOXLOCK_B_TILE == 8
            x_shared[unit][0] = vec4(
                LOAD_X(0u), LOAD_X(1u), LOAD_X(2u), LOAD_X(3u)
            );
            x_shared[unit][1] = vec4(
                LOAD_X(4u), LOAD_X(5u), LOAD_X(6u), LOAD_X(7u)
            );
#else
            x_shared[unit] = vec4(
                LOAD_X(0u), LOAD_X(1u), LOAD_X(2u), LOAD_X(3u)
            );
#endif
        }
        barrier();

        vec4 i0 = vec4(0.0);
        vec4 i1 = vec4(0.0);
        vec4 i2 = vec4(0.0);
        vec4 i3 = vec4(0.0);
        vec4 r0 = vec4(0.0);
        vec4 r1 = vec4(0.0);
        vec4 r2 = vec4(0.0);
        vec4 r3 = vec4(0.0);
#if VOXLOCK_B_TILE == 8
        vec4 i4 = vec4(0.0);
        vec4 i5 = vec4(0.0);
        vec4 i6 = vec4(0.0);
        vec4 i7 = vec4(0.0);
        vec4 r4 = vec4(0.0);
        vec4 r5 = vec4(0.0);
        vec4 r6 = vec4(0.0);
        vec4 r7 = vec4(0.0);
#endif
        for (uint k = 0u; k < INPUT; ++k) {
            vec4 weight = load_w4(w_direction + (k * HIDDEN + unit) * 4u);
#if VOXLOCK_B_TILE == 8
            vec4 xv0 = x_shared[k][0];
            vec4 xv1 = x_shared[k][1];
            i0 = fma(weight, vec4(xv0.x), i0);
            i1 = fma(weight, vec4(xv0.y), i1);
            i2 = fma(weight, vec4(xv0.z), i2);
            i3 = fma(weight, vec4(xv0.w), i3);
            i4 = fma(weight, vec4(xv1.x), i4);
            i5 = fma(weight, vec4(xv1.y), i5);
            i6 = fma(weight, vec4(xv1.z), i6);
            i7 = fma(weight, vec4(xv1.w), i7);
#else
            vec4 xv = x_shared[k];
            i0 = fma(weight, vec4(xv.x), i0);
            i1 = fma(weight, vec4(xv.y), i1);
            i2 = fma(weight, vec4(xv.z), i2);
            i3 = fma(weight, vec4(xv.w), i3);
#endif
        }
        for (uint k = 0u; k < HIDDEN; ++k) {
            vec4 weight = load_r4(r_direction + (k * HIDDEN + unit) * 4u);
#if VOXLOCK_B_TILE == 8
            vec4 hv0 = h_shared[k][0];
            vec4 hv1 = h_shared[k][1];
            r0 = fma(weight, vec4(hv0.x), r0);
            r1 = fma(weight, vec4(hv0.y), r1);
            r2 = fma(weight, vec4(hv0.z), r2);
            r3 = fma(weight, vec4(hv0.w), r3);
            r4 = fma(weight, vec4(hv1.x), r4);
            r5 = fma(weight, vec4(hv1.y), r5);
            r6 = fma(weight, vec4(hv1.z), r6);
            r7 = fma(weight, vec4(hv1.w), r7);
#else
            vec4 hv = h_shared[k];
            r0 = fma(weight, vec4(hv.x), r0);
            r1 = fma(weight, vec4(hv.y), r1);
            r2 = fma(weight, vec4(hv.z), r2);
            r3 = fma(weight, vec4(hv.w), r3);
#endif
        }
        vec4 g0 = i0 + r0;
        vec4 g1 = i1 + r1;
        vec4 g2 = i2 + r2;
        vec4 g3 = i3 + r3;
#if VOXLOCK_B_TILE == 8
        vec4 g4 = i4 + r4;
        vec4 g5 = i5 + r5;
        vec4 g6 = i6 + r6;
        vec4 g7 = i7 + r7;
#endif
        barrier();

        vec4 bias4 = vec4(
            bias.data[b_direction + unit * 4u],
            bias.data[b_direction + unit * 4u + 1u],
            bias.data[b_direction + unit * 4u + 2u],
            bias.data[b_direction + unit * 4u + 3u]
        );
        g0 += bias4;
        g1 += bias4;
        g2 += bias4;
        g3 += bias4;
#if VOXLOCK_B_TILE == 8
        g4 += bias4;
        g5 += bias4;
        g6 += bias4;
        g7 += bias4;
#endif
        vec4 input_gate0 = sigmoid4(vec4(g0.x, g1.x, g2.x, g3.x));
        vec4 output_gate0 = sigmoid4(vec4(g0.y, g1.y, g2.y, g3.y));
        vec4 forget_gate0 = sigmoid4(vec4(g0.z, g1.z, g2.z, g3.z));
        vec4 cell_gate0 = tanh_approx4(vec4(g0.w, g1.w, g2.w, g3.w));
        current_c0 = forget_gate0 * current_c0 + input_gate0 * cell_gate0;
        vec4 current_h0 = output_gate0 * tanh_approx4(current_c0);
#if VOXLOCK_B_TILE == 8
        vec4 input_gate1 = sigmoid4(vec4(g4.x, g5.x, g6.x, g7.x));
        vec4 output_gate1 = sigmoid4(vec4(g4.y, g5.y, g6.y, g7.y));
        vec4 forget_gate1 = sigmoid4(vec4(g4.z, g5.z, g6.z, g7.z));
        vec4 cell_gate1 = tanh_approx4(vec4(g4.w, g5.w, g6.w, g7.w));
        current_c1 = forget_gate1 * current_c1 + input_gate1 * cell_gate1;
        vec4 current_h1 = output_gate1 * tanh_approx4(current_c1);
        h_shared[unit][0] = current_h0;
        h_shared[unit][1] = current_h1;
        STORE_Y(0u, current_h0.x)
        STORE_Y(1u, current_h0.y)
        STORE_Y(2u, current_h0.z)
        STORE_Y(3u, current_h0.w)
        STORE_Y(4u, current_h1.x)
        STORE_Y(5u, current_h1.y)
        STORE_Y(6u, current_h1.z)
        STORE_Y(7u, current_h1.w)
#else
        h_shared[unit] = current_h0;
        STORE_Y(0u, current_h0.x)
        STORE_Y(1u, current_h0.y)
        STORE_Y(2u, current_h0.z)
        STORE_Y(3u, current_h0.w)
#endif
        barrier();
    }

    if (pc.store_state != 0u) {
#if VOXLOCK_B_TILE == 8
        vec4 h0 = h_shared[unit][0];
        vec4 h1 = h_shared[unit][1];
        STORE_STATE(0u, h0.x, current_c0.x)
        STORE_STATE(1u, h0.y, current_c0.y)
        STORE_STATE(2u, h0.z, current_c0.z)
        STORE_STATE(3u, h0.w, current_c0.w)
        STORE_STATE(4u, h1.x, current_c1.x)
        STORE_STATE(5u, h1.y, current_c1.y)
        STORE_STATE(6u, h1.z, current_c1.z)
        STORE_STATE(7u, h1.w, current_c1.w)
#else
        vec4 h0 = h_shared[unit];
        STORE_STATE(0u, h0.x, current_c0.x)
        STORE_STATE(1u, h0.y, current_c0.y)
        STORE_STATE(2u, h0.z, current_c0.z)
        STORE_STATE(3u, h0.w, current_c0.w)
#endif
    }
}
