// The dequantization oracle for the IQ1_M / IQ1_S types.
//
// The repository's `dequantize_row_iq1_m` / `dequantize_row_iq1_s` have to
// reproduce llama.cpp's own `dequantize_row_iq1_m` / `dequantize_row_iq1_s`
// bit for bit: these two types carry their scale *inside* the block (the
// IQ1_M super-scale is assembled out of four nibbles, the IQ1_S scale is a
// 3-bit field plus a sign bit in `qh`), so a mis-read scale is a
// *systematic* error, not a rounding difference -- and these are the lowest
// two i-quant tiers, where a systematic error is large enough to flip the
// greedy token (TODO-130).
//
// Protocol (stdin):
//   u32 kind | u32 nb | blocks[nb] | q8 side (read and ignored)
//     kind 5 = IQ1_S (50 bytes per super-block), kind 6 = IQ1_M (56 bytes)
// stdout:
//   the f32 bits of the dequantized row, one 8-digit lowercase hex number
//   per element, one element per line.
//
// Build it against the pinned llama.cpp checkout and point the repository's
// test at it with RMI_LLAMA_ORACLE.

#include "ggml.h"

// The block layouts, as llama.cpp defines them.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// These live in ggml-quants.c, which has no public header.
extern void dequantize_row_iq1_s(const block_iq1_s * x, float * y, int64_t k);
extern void dequantize_row_iq1_m(const block_iq1_m * x, float * y, int64_t k);

static void die(const char * what) {
    fprintf(stderr, "iq_dequant_oracle: %s\n", what);
    exit(1);
}

int main(void) {
    uint32_t kind = 0;
    uint32_t nb = 0;
    if (fread(&kind, sizeof(kind), 1, stdin) != 1) die("short read (kind)");
    if (fread(&nb, sizeof(nb), 1, stdin) != 1) die("short read (nb)");

    size_t block_size = 0;
    switch (kind) {
        case 5: block_size = sizeof(block_iq1_s); break;
        case 6: block_size = sizeof(block_iq1_m); break;
        default: die("kind must be 5 (iq1_s) or 6 (iq1_m)");
    }
    const size_t q8_size = sizeof(float) + QK_K + 16 * sizeof(int16_t);

    uint8_t * blocks = (uint8_t *) malloc((size_t) nb * block_size);
    if (!blocks) die("out of memory");
    if (fread(blocks, 1, (size_t) nb * block_size, stdin) != (size_t) nb * block_size) {
        die("short read (blocks)");
    }

    uint8_t * q8 = (uint8_t *) malloc((size_t) nb * q8_size);
    if (!q8) die("out of memory");
    if (fread(q8, 1, (size_t) nb * q8_size, stdin) != (size_t) nb * q8_size) {
        die("short read (q8)");
    }

    const int64_t n = (int64_t) nb * QK_K;
    float * y = (float *) malloc((size_t) n * sizeof(float));
    if (!y) die("out of memory");

    if (kind == 5) {
        dequantize_row_iq1_s((const block_iq1_s *) blocks, y, n);
    } else {
        dequantize_row_iq1_m((const block_iq1_m *) blocks, y, n);
    }

    for (int64_t i = 0; i < n; i++) {
        uint32_t bits;
        memcpy(&bits, &y[i], sizeof(bits));
        printf("%08x\n", bits);
    }
    return 0;
}
