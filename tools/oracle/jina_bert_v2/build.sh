#!/bin/sh
set -eu
pin=b96806d96061049a5b574269b049bf6241d63d46
test "$#" -eq 2 || { echo "usage: $0 LLAMA_CPP_CHECKOUT WORK_DIR" >&2; exit 2; }
source_dir=$(CDPATH= cd -- "$1" && pwd)
test "$(git -C "$source_dir" rev-parse HEAD)" = "$pin" || { echo "expected llama.cpp $pin" >&2; exit 1; }
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
clone_dir=$2/llama.cpp
build_dir=$2/build
git clone --shared --no-checkout "$source_dir" "$clone_dir"
git -C "$clone_dir" checkout --detach "$pin"
cp "$script_dir/oracle.cpp" "$clone_dir/examples/eval-callback/eval-callback.cpp"
python3 - "$clone_dir/src/models/bert.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
marker = '        // input for next layer\n'
assert source.count(marker) == 1
source = source.replace(marker, '        cb(cur, "layer_out", il);\n' + marker)
for old, new in [("inp_embd", "rmi_embedding"), ("inp_norm", "rmi_embedding_norm"),
                 ("Qcur", "rmi_q"), ("Kcur", "rmi_k"), ("Vcur", "rmi_v"),
                 ("kqv_out", "rmi_attention"), ("ffn_inp", "rmi_ffn_input"),
                 ("layer_out", "rmi_layer_output")]:
    source = source.replace('"' + old + '"', '"' + new + '"')
path.write_text(source)
PY
# The `gemma-embedding` arch needs its own checkpoint names: the BERT family
# set does not exist in that graph (no embedding LayerNorm, four norms per
# layer, QK norms, a post-attention norm, no FFN bias).
python3 - "$clone_dir/src/models/gemma-embedding.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
# The post-FFN norm's callback carries no layer index upstream, so all 24
# layers would land under one name. Give it the layer like its siblings.
old = 'cb(cur, "ffn_post_norm", -1);'
assert source.count(old) == 1
source = source.replace(old, 'cb(cur, "ffn_post_norm", il);')
# The attention output has no callback upstream. Add one so the checkpoint set
# covers the projection the way the BERT family set does.
marker = "                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f, il);\n"
assert source.count(marker) == 1
source = source.replace(marker, marker + '            cb(cur, "rmi_attention", il);\n')
for old, new in [("inp_scaled", "rmi_inp_scaled"), ("attn_norm", "rmi_attn_norm"),
                 ("Qcur_normed", "rmi_q_normed"), ("Kcur_normed", "rmi_k_normed"),
                 ("Qcur", "rmi_q"), ("Kcur", "rmi_k"), ("Vcur", "rmi_v"),
                 ("attn_post_norm", "rmi_attn_post_norm"), ("sa_out", "rmi_sa_out"),
                 ("ffn_norm", "rmi_ffn_norm"), ("ffn_out", "rmi_ffn_output"),
                 ("ffn_post_norm", "rmi_ffn_post_norm"), ("l_out", "rmi_l_out"),
                 ("result_norm", "rmi_result_norm")]:
    source = source.replace('"' + old + '"', '"' + new + '"')
path.write_text(source)
PY
# `build_pooling` and `build_dense_out` both call back under the name
# `result_embd_pooled`, and a checkpoint with two tensors under one name is
# unreadable. The dense head is the second of the two, so it gets its own
# name; the BERT family checkpoints do not use the dense head at all, so
# their manifest is unchanged.
python3 - "$clone_dir/src/llama-graph.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
old = """    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);"""
new = """    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "rmi_dense_out", -1);"""
assert source.count(old) == 1
source = source.replace(old, new)
path.write_text(source)
PY
# SSE2 is x86-64 baseline and the command line cannot switch it off:
# ggml's own headers include <immintrin.h>, and that header defines
# `__SSE2__` itself, so the `#elif defined(__SSE2__)` branches in
# vec.h / vec.cpp still compile in even with `-U__SSE2__` on the command
# line (the preprocessed TU proves it). Under SSE2,
# `ggml_vec_cvar_f32` reduces the LayerNorm variance in f32 with a
# vector order and `ggml_vec_soft_max_f32` reduces the softmax
# denominator the same way, while their scalar fallbacks reduce in f64
# sequentially -- so an SSE2 oracle and a scalar oracle disagree by
# about one ULP on every normalized activation, and the bit-exact
# comparison against the Rust side (which reduces in f64) cannot pass.
# The switch therefore has to happen in the source. This is the same
# layer `tools/oracle/shared/build_llama_oracle.sh` turns off with
# `RMI_ORACLE_SCALAR=1`; the switch and the flag set live in
# `tools/oracle/shared/scalar_oracle.sh`, so every builder builds the
# same scalar oracle.
scalar_flags=$(sh "$script_dir/../shared/scalar_oracle.sh" "$clone_dir" scalar)
# The scalar build has to defeat the compiler's auto-vectorizer as well, and
# that flag is compiler-specific: clang and gcc spell it differently.
flags=$(printf '%s\n' "$scalar_flags" | sed -n '1p;2p' | tr '\n' ' ')
isa=$(printf '%s\n' "$scalar_flags" | sed -n 3p)
# `GGML_NATIVE=OFF` alone is not a scalar oracle: it only drops
# `-march=native`, while ggml's own defaults still enable AVX / AVX2 / FMA /
# F16C / SSE4.2 (`INS_ENB` is ON unless the compiler defaults to non-native),
# so the SIMD kernels compile in and the "scalar" oracle is a SIMD one. On
# ARM the C flags below (`-U__ARM_NEON`) have the same effect, which is why a
# conclusion recorded on ARM still stands; on x86 these switches are what
# makes the build scalar. See tools/oracle/shared/build_llama_oracle.sh and
# docs/develop/REFERENCE_IMPLEMENTATIONS.md.
cmake -S "$clone_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DBUILD_SHARED_LIBS=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF \
    -DGGML_CCACHE=OFF -DGGML_LLAMAFILE=OFF -DGGML_METAL=OFF -DGGML_NATIVE=OFF \
    -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
    $isa
cmake --build "$build_dir" --target llama-eval-callback --parallel "${RMI_BUILD_JOBS:-4}"
