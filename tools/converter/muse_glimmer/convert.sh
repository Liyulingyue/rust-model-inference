#!/bin/sh
# Use the upstream Muse Glimmer Q/K permutation, norm folding and vision export.
set -eu

if [ "$#" -ne 4 ]; then
    echo "Usage: $0 LLAMA_CPP_DIR HF_MODEL_DIR OUTPUT_DIR f32|f16|bf16|q8_0|q4_k_m|q5_k_m|q6_k" >&2
    exit 2
fi

llama_dir=$1
source_dir=$2
output_dir=$3
precision=$4
converter="$llama_dir/convert_hf_to_gguf.py"
quantize="$llama_dir/build/bin/llama-quantize"
case "$precision" in
    f32|f16|bf16|q8_0) ;;
    q4_k_m|q5_k_m|q6_k) test -x "$quantize" ;;
    *) echo "Unsupported export type: $precision" >&2; exit 2 ;;
esac

mkdir -p "$output_dir"
text="$output_dir/muse-glimmer-${precision}.gguf"
vision="$output_dir/mmproj-muse-glimmer-${precision}.gguf"
test ! -e "$text" && test ! -e "$vision" || {
    echo "Refusing to overwrite $text or $vision" >&2
    exit 1
}

work_dir=$(mktemp -d "$output_dir/.muse-glimmer-export.XXXXXX")
trap 'rm -f "$work_dir/text.gguf" "$work_dir/vision.gguf" "$work_dir/text-bf16.gguf" && rmdir "$work_dir"' EXIT
staged_text="$work_dir/text.gguf"
staged_vision="$work_dir/vision.gguf"

case "$precision" in
    f32|f16|bf16|q8_0)
        python3 "$converter" "$source_dir" --outtype "$precision" --outfile "$staged_text"
        python3 "$converter" "$source_dir" --mmproj --outtype "$precision" --outfile "$staged_vision"
        ;;
    *)
        python3 "$converter" "$source_dir" --outtype bf16 --outfile "$work_dir/text-bf16.gguf"
        "$quantize" "$work_dir/text-bf16.gguf" "$staged_text" "$precision"
        rm "$work_dir/text-bf16.gguf"
        python3 "$converter" "$source_dir" --mmproj --outtype q8_0 --outfile "$staged_vision"
        ;;
esac

mv -n "$staged_text" "$text"
if test -e "$staged_text"; then
    echo "Refusing to overwrite $text" >&2
    exit 1
fi
if ! mv -n "$staged_vision" "$vision" || test -e "$staged_vision"; then
    rm -f "$text"
    echo "Cannot publish $vision" >&2
    exit 1
fi
