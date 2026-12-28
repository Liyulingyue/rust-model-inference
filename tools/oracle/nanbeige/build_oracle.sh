#!/bin/sh
set -eu

pin=b96806d96061049a5b574269b049bf6241d63d46
if [ "$#" != 1 ]; then
    echo "usage: $0 LLAMA_CPP_CHECKOUT" >&2
    exit 2
fi
llama_dir=$(CDPATH= cd -- "$1" && pwd)
if [ "$(git -C "$llama_dir" rev-parse HEAD)" != "$pin" ]; then
    echo "llama.cpp must be pinned to $pin" >&2
    exit 1
fi
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d "${TMPDIR:-/tmp}/nanbeige-oracle.XXXXXX")
git -C "$llama_dir" archive "$pin" | tar -x -C "$work"
printf '%s\n' "$pin" > "$work/ORACLE_COMMIT"

# Turn the SSE2 layer off in the *source*.
#
# `-U__SSE2__` on the command line does NOT take that layer off: ggml's own
# headers include <emmintrin.h>, and the Intel intrinsics headers define
# `__SSE2__` themselves, so the `#elif defined(__SSE2__)` branches in
# vec.h / vec.cpp still compile in.  What they carry is the polynomial `exp`
# behind `ggml_v_silu` (so the SwiGLU product is not libm's `expf`), plus the
# vector-order reductions in `ggml_vec_cvar_f32` and `ggml_vec_soft_max_f32`.
# An x86-64 oracle that keeps them is an SSE2 oracle, and it cannot be
# compared bit-for-bit with this repository's scalar path: the first SwiGLU
# tensor differs in 26.5% of its elements (measured 2026-12-18, 1-4 ULP,
# 3.07e-7 relative) because the oracle's SiLU is the SSE2 polynomial and the
# repository's scalar SiLU is libm `expf`.
#
# `GGML_RMI_NO_SSE2` is the source-level switch: it turns the SSE2 branches
# off wherever they are guarded by `defined(__SSE2__)`, so the whole vector
# path falls back to the scalar functions (libm `expf`, f64 reductions) --
# which is exactly what this repository's `RMI_SCALAR=1` build does.
# ARM is untouched: the NEON branch is guarded separately.
python3 - "$work" <<'PY'
import sys
from pathlib import Path

work = Path(sys.argv[1])
for rel in ("ggml/src/ggml-cpu/vec.h", "ggml/src/ggml-cpu/vec.cpp"):
    path = work / rel
    text = path.read_text()
    if "GGML_RMI_NO_SSE2" in text:
        continue
    if "defined(__SSE2__)" not in text:
        raise SystemExit(f"{rel}: no __SSE2__ guard to switch off")
    path.write_text(
        text.replace(
            "defined(__SSE2__)",
            "(defined(__SSE2__) && !defined(GGML_RMI_NO_SSE2))",
        )
    )
PY

# Reuse the shared trace writer; specialize only Nanbeige's checkpoint names.
python3 - "$script_dir/../shared/llama-scalar-trace.patch" "$work" <<'PY'
import sys
from pathlib import Path

patch, work = Path(sys.argv[1]), Path(sys.argv[2])
section = patch.read_text().split('diff --git ')[1]
body, in_hunk = [], False
for line in section.splitlines():
    if line.startswith('@@'):
        in_hunk = True
    elif in_hunk and line.startswith(('+', ' ')):
        body.append(line[1:])
source = '\n'.join(body) + '\n'
source = source.replace('"q_norm-", "k_norm-",',
    '"Qcur-", "Kcur-", "Vcur-", "attn_out-", "ffn_inp-", "l_out-", "loop_norm-",')
source = source.replace('get("v_proj" + suffix)', 'get("Vcur" + suffix)')
source = source.replace('get("q_norm" + suffix).ne[0]', 'q_proj.ne[0]')
start = source.index('            write_tensor("q_norm"')
end = source.index('            write_tensor("attn_values"', start)
source = source[:start] + '''            write_tensor("q_rope", layer, step, {n_embd_q}, get("Qcur" + suffix).values);
            write_tensor("k_rope", layer, step, {n_embd_gqa}, get("Kcur" + suffix).values);
''' + source[end:]
start = source.index('            write_tensor("ffn_gate"')
end = source.index('            write_tensor("ffn_silu_gate"', start)
source = source[:start] + source[end:]
for old, new in [('attn_proj', 'attn_out'), ('post_attn_residual', 'ffn_inp'), ('post_ffn_residual', 'l_out')]:
    source = source.replace(f'get("{old}" + suffix)', f'get("{new}" + suffix)')
source = source.replace('        }\n        write_tensor("result_norm"',
    '            if (tensors_.count("loop_norm" + suffix)) { write_tensor("loop_norm", layer, step, {n_embd}, get("loop_norm" + suffix).values); }\n        }\n        write_tensor("result_norm"')
source = source.replace('index < max_tokens;', 'index < max_tokens - 1;')
source = source.replace('    trace.write_tokens("prompt_ids", prompt);',
    '    trace.write_tokens("prompt_ids", prompt);\n    if (std::getenv("RMI_TOKENIZE_ONLY")) { return true; }')
for kind in ('k', 'v'):
    source = source.replace(f'params.cache_type_{kind} = GGML_TYPE_F32;',
        f'params.cache_type_{kind} = std::getenv("RMI_NANBEIGE_F16") ? GGML_TYPE_F16 : GGML_TYPE_F32;')
(work / 'examples/eval-callback/eval-callback.cpp').write_text(source)
model = work / 'src/models/nanbeige.cpp'
source = model.read_text()
needle = '                    n_embd_head, n_head, n_head_kv, il);'
assert source.count(needle) == 1
source = source.replace(needle, needle + '\n            cb(Qcur, "q_proj", il);\n            cb(Kcur, "k_proj", il);')
source = source.replace('cb(cur, "ffn_out", il);', 'cb(cur, "ffn_down", il);', 1)
model.write_text(source)
PY

# `-U__SSE2__` takes off the one layer a cmake flag cannot: SSE2 is x86-64
# baseline, and under it ggml reduces the LayerNorm variance and the softmax
# denominator in f32 with a vector order while its scalar fallbacks reduce in
# f64. Safe here because this script only builds `llama-eval-callback`; the
# vendored miniaudio (mtmd tools) needs SSE2 to compile.
#
# The flag alone is NOT enough on x86-64: <emmintrin.h> defines `__SSE2__`
# again, so the SSE2 branches survive it. The source-level switch above
# (`GGML_RMI_NO_SSE2`) is what actually removes them.
cpu_flags="-U__ARM_NEON -U__ARM_NEON__ -U__SSE2__ -DGGML_RMI_NO_SSE2 -ffp-contract=off"
if [ "${RMI_ORACLE_SIMD:-0}" = 1 ]; then
    cpu_flags=""
fi
# `GGML_NATIVE=OFF` alone is not a scalar oracle: it only drops
# `-march=native`, while ggml's own defaults still enable AVX / AVX2 / FMA /
# F16C / SSE4.2 (`INS_ENB` is ON unless the compiler defaults to non-native),
# so the SIMD kernels compile in and the "scalar" oracle is a SIMD one. On
# ARM the C flags below (`-U__ARM_NEON`) have the same effect, which is why a
# conclusion recorded on ARM still stands; on x86 these switches are what
# makes the build scalar. See tools/oracle/shared/build_llama_oracle.sh and
# docs/develop/REFERENCE_IMPLEMENTATIONS.md.
cmake -S "$work" -B "$work/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$cpu_flags" \
    -DCMAKE_CXX_FLAGS="$cpu_flags" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_ACCELERATE=OFF \
    -DGGML_BLAS=OFF -DGGML_METAL=OFF -DGGML_OPENMP=OFF \
    -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DGGML_SSE42=OFF -DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF \
    -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_AMX=OFF -DGGML_CPU_ALL_VARIANTS=OFF
cmake --build "$work/build" --target llama-eval-callback --parallel "${RMI_BUILD_JOBS:-4}"
echo "$work/build/bin/llama-eval-callback"
