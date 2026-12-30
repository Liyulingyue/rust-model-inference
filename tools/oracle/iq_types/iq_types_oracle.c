// The oracle for the IQ-type dot products.
//
// The repository's `iq_avx2_matches_llama_cpp_oracle_bitwise` test pushes
// the same random super-blocks through this harness and through the AVX2
// kernel, and requires the f32 bits to match. On aarch64 the kernel that
// has to match is the NEON one, and the oracle has to be llama.cpp's **ARM**
// kernel -- the x86 oracle reduces in a different order, so it is a
// different number.
//
// So this harness links the pinned llama.cpp build and calls the ARM NEON
// kernel it ships. Build it on the machine whose architecture you want to
// compare against; see README.md.
//
// Protocol (the same one the x86 harness uses):
//
//   stdin:  u32 kind | u32 nb | blocks[nb] | per block:
//             f32 d | i8 qs[256] | i16 bsums[16]
//   stdout: the f32 result's bits, as 8 lowercase hex digits
//
// The kind selects which of the seven IQ kernels the harness calls; the
// block that follows is that type's super-block, byte for byte as llama.cpp
// lays it out.

#include "ggml.h"
#include "ggml-cpu.h"

// The dot products are internal to ggml-cpu; this is where they are declared.
#include "ggml-cpu/quants.h"

// The block layouts, as llama.cpp defines them.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char * what) {
    fprintf(stderr, "iq_types_oracle: %s\n", what);
    exit(1);
}

static void read_exact(void * dst, size_t n) {
    if (fread(dst, 1, n, stdin) != n) {
        die("short read");
    }
}

int main(void) {
    // The x86 vec_dot kernels are chosen by `ggml_cpu_init()`: without it the
    // CPU features are not probed and the kernel returns zero. The harness
    // used to skip this call, so every comparison it produced was "the
    // oracle says 0" -- which reads as "the repository is wrong" and is
    // nothing of the kind.
    ggml_cpu_init();

    uint32_t kind = 0;
    uint32_t nb = 0;
    read_exact(&kind, sizeof(kind));
    read_exact(&nb, sizeof(nb));

    // The super-block size depends on the type.
    size_t block_size = 0;
    switch (kind) {
        case 0: block_size = sizeof(block_iq2_xxs); break;
        case 1: block_size = sizeof(block_iq2_xs);  break;
        case 2: block_size = sizeof(block_iq2_s);   break;
        case 3: block_size = sizeof(block_iq3_xxs); break;
        case 4: block_size = sizeof(block_iq3_s);   break;
        case 5: block_size = sizeof(block_iq1_s);   break;
        case 6: block_size = sizeof(block_iq1_m);   break;
        default: die("unknown kind");
    }

    uint8_t * blocks = (uint8_t *) malloc((size_t) nb * block_size);
    if (!blocks) die("out of memory");
    read_exact(blocks, (size_t) nb * block_size);

    // The q8_K side: the delta, then 256 bytes of activations, then the
    // sixteen sums of sixteen activations.
    const size_t q8_size = sizeof(float) + QK_K + 16 * sizeof(int16_t);
    uint8_t * q8 = (uint8_t *) malloc((size_t) nb * q8_size);
    if (!q8) die("out of memory");
    read_exact(q8, (size_t) nb * q8_size);

    float result = 0.0f;
    const int n = (int) nb * QK_K;
    switch (kind) {
        case 0: ggml_vec_dot_iq2_xxs_q8_K(n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 1: ggml_vec_dot_iq2_xs_q8_K (n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 2: ggml_vec_dot_iq2_s_q8_K  (n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 3: ggml_vec_dot_iq3_xxs_q8_K(n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 4: ggml_vec_dot_iq3_s_q8_K  (n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 5: ggml_vec_dot_iq1_s_q8_K  (n, &result, 0, blocks, 0, q8, 0, 1); break;
        case 6: ggml_vec_dot_iq1_m_q8_K  (n, &result, 0, blocks, 0, q8, 0, 1); break;
    }

    uint32_t bits;
    memcpy(&bits, &result, sizeof(bits));
    printf("%08x\n", bits);
    return 0;
}
