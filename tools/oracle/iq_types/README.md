# IQ2 / IQ3 / IQ1 x Q8_K dot-product oracle

A standalone C program that calls **llama.cpp's own** dot-product kernels
for the seven IQ types, so the repository's kernels can be compared against
them **bit for bit**.

## Why this exists

The repository has two ports of these kernels: the AVX2 ones (x86) and the
NEON ones (aarch64). Neither can be compared against a scalar reference to
the last bit -- they reduce in a different order than the scalar code does,
so they differ by a few ULP, and "a few ULP" is not a strong enough
statement to catch a mistake in the reduction order.

Comparing against **llama.cpp** is stronger, but only if the oracle runs the
kernel of the *same architecture*: llama.cpp's x86 AVX2 kernel and its ARM
NEON kernel reduce in different orders, so they are different numbers. The
x86 harness therefore cannot answer the aarch64 question.

That is why this harness is built from a llama.cpp checkout **on the
machine that runs the comparison**: the ARM build calls the ARM NEON
kernel, the x86 build calls the x86 AVX2 kernel.

## Building it

```sh
git clone https://github.com/ggml-org/llama.cpp /path/to/llama.cpp
git -C /path/to/llama.cpp checkout b96806d96061049a5b574269b049bf6241d63d46
LLAMA_SRC=/path/to/llama.cpp ./build.sh
```

The script refuses to build against a checkout that is not at the pinned
commit: the kernels change between llama.cpp versions, so the comparison is
only meaningful against the pinned one.

`GGML_NATIVE=ON` makes ggml pick the kernels of the machine it is built on,
which is the whole point -- the oracle has to run the same code path as the
code under test.

## Running the comparison

```sh
RMI_LLAMA_ORACLE=$PWD/iq_types_oracle \
  cargo test --locked --lib -- --ignored ops::quant::avx2_kq_parity
```

(`avx2_kq_parity` is the x86 module; on aarch64 the same comparison lives in
`ops::quant::neon_parity`.)

`RMI_LLAMA_ORACLE` points at the executable. The test is `#[ignore]`d
because it needs this tool; without the environment variable it does
nothing.

The oracle links ggml dynamically, so the shared libraries have to be
findable at run time. The build script bakes the path into the binary with
`-rpath`, so no `LD_LIBRARY_PATH` is needed.

### The harness has to call `ggml_cpu_init()`

This is not a detail. ggml converts f16 to f32 through a **lookup table**
(`ggml_table_f32_f16`, 256 KB) on x86, and that table is filled in by
`ggml_cpu_init()`. Until it runs, every f16 reads as **zero**.

Every one of these seven types scales its blocks by an f16 value, so a
harness that skips the call multiplies the whole dot product by zero and
answers `0` for **every** input -- which reads like "the repository's kernel
is wrong" and is nothing of the kind. The harness calls `ggml_cpu_init()`
for exactly this reason.

The dequantization oracle (`iq_dequant_oracle`, below) does **not** need
the call: `dequantize_row_iq1_s` / `dequantize_row_iq1_m` live in
ggml-quants.c, the base library, which converts f16 with bit arithmetic.

## The two harnesses

`build.sh` builds two executables:

| binary                | what it calls                                   | output |
| --------------------- | ----------------------------------------------- | ------ |
| `iq_types_oracle`     | llama.cpp's IQ **dot product** kernels            | one hex number |
| `iq_dequant_oracle`   | llama.cpp's `dequantize_row_iq1_s` / `_iq1_m`     | one hex number per element |

The dequantization one is a separate binary because it answers a different
question: the dot products are checked by `avx2_kq_parity` (x86) and
`neon_parity` (aarch64), while the dequantization -- what the Vulkan path
falls back to -- had no check at all. It is compared by
`iq1_dequant_parity::iq1_dequant_matches_llama_cpp_oracle_bitwise`:

```sh
RMI_LLAMA_DEQUANT_ORACLE=$PWD/iq_dequant_oracle \
  cargo test --locked --lib -- --ignored ops::quant::iq1_dequant_parity
```

## The protocol

The harness reads a binary payload on stdin and writes the f32 bits of the
result on stdout, as eight hex digits:

```text
u32 kind | u32 nb | blocks[nb] | per q8_K block:
  f32 d | i8 qs[256] | i16 bsums[16]
```

`kind` selects the kernel:

| kind | type         | super-block |
| ---- | ------------ | ----------- |
| 0    | `iq2_xxs`    | 66 bytes    |
| 1    | `iq2_xs`     | 74 bytes    |
| 2    | `iq2_s`      | 82 bytes    |
| 3    | `iq3_xxs`    | 98 bytes    |
| 4    | `iq3_s`      | 110 bytes   |
| 5    | `iq1_s`      | 50 bytes    |
| 6    | `iq1_m`      | 56 bytes    |

The blocks are byte for byte what llama.cpp stores, so the payload can be
anything -- the repository's test uses random bytes with the scale fields
pinned to finite values.

The dequantization harness speaks the same payload, but answers one hex
number **per element** (one line each) instead of one number for the whole
dot product.

## What the comparison proves

The repository's aarch64 kernels reproduce llama.cpp's ARM kernels to the
last bit, which pins down:

* the integer products (which value is paired with which activation, which
  sign applies to which lane, which scale applies to which group), and
* the float reduction order, including the fused multiply-adds. llama.cpp
  is compiled with the C compiler's default floating-point contraction, so
  `a += b * c` is a single fused operation there; the Rust ports use
  `mul_add` to reproduce it.

The dequantization comparison pins down the **scale decoding** of the two
lowest i-quant tiers: the IQ1_M super-scale is assembled out of four
nibbles in the block's `scales` field and the IQ1_S scale is a 3-bit field
plus a sign bit in `qh`, so a mis-read scale is a systematic error, not a
rounding difference.
