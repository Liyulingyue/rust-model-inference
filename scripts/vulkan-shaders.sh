#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
shader_names=(
    arktts
    stream_affine
    stream_attention
    stream_bf16
    stream_bf16_vector
    stream_filter
    stream_gate
    stream_hift
    stream_linear
    stream_map
    stream_norm
    stream_q8
    stream_relative
    stream_scan
    stream_taps
    stream_vector
    bias_gelu
    bias_relu
    bias_gelu_exact
    attention_exact
    fsmn_shift
    layer_norm_rows
    split_qkv_rows
    dory
    dory_matmul
    q8_matmul
    q8_matmul_short
    q8_matmul_dp4a
    q8_matmul_grouped_dp4a
    q8_matmul_cooperative_dp4a
    q8_matmul_cooperative_direct
    quantize_q8_0
    quantize_q8_k
    q8_matmul_grouped
    f32_dot_scale
    sigmoid_scale_add
    q8_expert_flat
    q8_expert_gemv
    q2_k_matmul
    q3_k_matmul
    trellis
    weight_only_matmul
    weight_only_matmul_extended
    q4_k_weight_only_tiled
    cached_attention
    q4_0_matmul
    q4_0_matmul_tiled_dp4a
    q4_0_matmul_tiled_dp4a_add
    q4_0_weight_only_tiled
    q4_0_weight_only_small
    q4_0_matvec_dp4a
    q4_0_folded_matmul
    q4_0_folded_matmul_dp4a
    q4_1_matmul
    q4_k_matmul
    q4_k_matmul_tiled_dp4a
    q4_k_matmul_cooperative
    q4_k_matmul_cooperative_direct
    q5_0_matmul
    q5_1_matmul
    q1_0_matmul
    nvfp4_matmul
    iq4_nl_matmul
    iq1_m_matmul
    iq1_s_matmul
    iq2_s_matmul
    iq2_xs_matmul
    iq2_xxs_matmul
    iq3_s_matmul
    iq3_xxs_matmul
    iq4_xs_matmul
    pack_expert_pairs
    q4_k_pairs
    q4_k_quads
    q5_k_pairs
    q6_k_pairs
    q8_0_weight_only_tiled
    sigmoid_moe_route
    nemotron_moe_route
    nemotron_moe_reduce
    q5_k_matmul
    q5_k_matmul_tiled_dp4a
    q5_k_matmul_cooperative
    q5_k_matmul_cooperative_direct
    q6_k_matmul
    f16_matmul
    bf16_matmul
    f32_matmul
    mlx_affine_matmul
    rms_norm
    rms_norm_compensated
    rms_norm_exact
    motubrain_rms
    motubrain_pointwise
    motubrain_euler
    qk_norm_rope
    qk_norm_rope_interleaved
    kv_write
    kv_write_external
    attention_scores
    attention_scores_external
    softmax
    softmax_exact
    attention_values
    attention_values_external
    attention_values_f32
    attention_values_f32_external
    timestral
    bonsai_hadamard
    qwen35_dense_prepare
    qwen35_attention
    qwen35_attention_online
    qwen35_recurrent_conv
    qwen35_recurrent_ssm
    qwen35_moe_route
    qwen35_moe_reduce
    bandwidth_probe
    fma_probe
    qwen4_hc_elementwise
    qwen4_hc_split_k
    qwen4_moe_route
    qwen4_moe_reduce
    keepalive
    silu_mul
    add
    add_bias
    layer_norm
    layer_norm_exact
    moe_reduce
    adaln_modulate
    q8_matmul_tiled_dp4a
    q8_matmul_tiled_dp4a_wide
    q8_matmul_tiled_dp4a_wide_add
    q8_matmul_tiled_dp4a_transposed
    q8_matmul_tiled_dp4a_wide_transposed
    q8_matmul_tiled_dp4a_wide_add_transposed
    q8_matmul_tiled_dp4a_compact
    f16_matmul_tiled
    f16_weight_only_tiled
    f16_prepared_tiled
    attention_scores_tiled
    attention_prepared_f16_fused
    float_matmul_tiled
    float_matmul_small
    embedding_rope
    gated_cached_attention
    sample_candidates
    sample_merge
    sample_pick
    gated_short_attention
    attention_online
    attention_online_external
    attention_online_multi
    attention_online_multi_f16
    attention_online_compact
    attention_online_wide
    attention_noncausal_math
    kv_append_external
    paddleocr_vl_vision
    usvg_vision_attention
    usvg_vision_relative_bias
    usvg_vision_layout
    usvg_vision_norm
    usvg_moe_route
    usvg_argmax
    conv3d_tiled
    sensenova_mhc
    conv1d_tiled
    auk_fir
    auk_snake
    auk_interleave
    auk_scale
    q8_matmul_transposed
    relu_square
    kv_write_f32
    attention_scores_f32
    attention_values_f32_kv
    softmax_f32
    softmax_f32_exact
    nemotron_h_ssm_conv
    nemotron_h_ssm_dt
    nemotron_h_ssm_scan
    nemotron_h_ssm_gate
    nemotron_h_ssm_norm
    pivo_linear
    pivo_rope
    pivo_attention
    pivo_rms_norm
    pivo_conv1d
    pivo_swiglu
    pivo_silu
    sophon_audio
    tessera_block
    tessera_clip
    tessera_sample
    tessera_commit
    wan_gelu_exact
    wan_ffn_act
    voxlock_lstm_gate4_f16
    voxlock_lstm_gate4_b8_f16
    voxlock_batched_gemm
    voxlock_batched_gemm_wide
    voxlock_batched_gemm_arena
    voxlock_projection
    voxlock_band_norm
    voxlock_comm_norm
    voxlock_residual_add
    voxlock_cross_fuse
    q8_matmul_lane_row
    q8_matmul_lane_row_dp4a
    float_matmul_small_wide
    q8_matmul_cooperative_prefetch
)
# The variants of a shader: the same source, compiled with other constants.
#
# The convolution's tile is wide, because a convolution has many output
# channels; the decoder's last layer has three, so it gets a narrow tile
# of its own. The list is "name source defines...".
shader_variants=(
    "conv3d_tiled_small conv3d_tiled -DCONV3D_CHANNELS=4u -DCONV3D_TM=1u -DCONV3D_TN=4u"
)
# The shaders that are hand-assembled SPIR-V.
#
# The cooperative matrix extension is not implemented by the GLSL compiler,
# so the kernel that uses it is written as SPIR-V assembly and assembled with
# spirv-as. These shaders have no `.comp` source.
spirv_shader_names=(
    coop_gemm_f16
)
manifest="$root_dir/shaders/manifest.sha256"

for tool in glslangValidator spirv-dis spirv-val spirv-opt spirv-as; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "missing required tool: $tool" >&2
        exit 1
    fi
done

compile_shader() {
    local name="$1"
    if [[ " ${spirv_shader_names[*]} " == *" $name "* ]]; then
        spirv-as --target-env vulkan1.1 \
            "$root_dir/shaders/spirv/$name.spvasm" -o "$2" || return
        return
    fi
    glslangValidator -V --target-env vulkan1.1 \
        "$root_dir/shaders/glsl/$1.comp" -o "$2" || return
    if [[ "$1" == "sophon_audio" ]]; then
        # Regenerate this optimized module with the same toolchain as Vulkan CI.
        spirv-opt -O --strip-debug "$2" -o "$2"
    fi
}

# Compile a variant: the same source as another shader, with other
# constants. The variant is "name source defines...".
compile_variant() {
    local variant="$1"
    local out="${variant%% *}"
    local rest="${variant#* }"
    local source="${rest%% *}"
    glslangValidator -V --target-env vulkan1.1 \
        "$root_dir/shaders/glsl/$source.comp" ${rest#* } -o "$2" || return
}

compare_spirv_modules() {
    python3 - "$1" "$2" <<'PY'
import pathlib
import struct
import sys

left = bytearray(pathlib.Path(sys.argv[1]).read_bytes())
right = bytearray(pathlib.Path(sys.argv[2]).read_bytes())
if len(left) < 20 or len(right) < 20:
    raise SystemExit("SPIR-V module is missing its header")
if left[:4] != right[:4] or left[:4] != b'\x03\x02\x23\x07':
    raise SystemExit("SPIR-V magic mismatch")
# glslang and spirv-opt identify themselves in the generator word and may
# choose different valid ID bounds. The module body must remain identical.
struct.pack_into('<II', left, 8, 0, 0)
struct.pack_into('<II', right, 8, 0, 0)
if left != right:
    raise SystemExit("SPIR-V module bodies differ")
PY
}

# Compile `name` into `out`, keeping the already checked-in SPIR-V when the
# local glslangValidator lacks GL_EXT_integer_dot_product. The dot-product
# shaders are assembled with spirv-as, so the checked-in binary is
# authoritative for them and a rebuild must not fail the run.
compile_shader_or_keep() {
    local out="$2" log rebuilt
    log=$(mktemp)
    rebuilt="$out.rebuilt"
    if compile_shader "$1" "$rebuilt" >"$log" 2>&1; then
        mv "$rebuilt" "$out"
        rm -f "$log"
        return 0
    fi
    rm -f "$rebuilt"
    if grep -Fq "extension not supported: GL_EXT_integer_dot_product" "$log"; then
        echo "$1: rebuild skipped (compiler lacks GL_EXT_integer_dot_product); keeping checked-in SPIR-V" >&2
        rm -f "$log"
        return 0
    fi
    cat "$log" >&2
    rm -f "$log"
    return 1
}

hash_files() {
    local files=()
    for name in "${shader_names[@]}"; do
        files+=("shaders/glsl/$name.comp" "shaders/bin/$name.spv")
    done
    for name in "${spirv_shader_names[@]}"; do
        files+=("shaders/spirv/$name.spvasm" "shaders/bin/$name.spv")
    done
    for variant in "${shader_variants[@]}"; do
        files+=("shaders/bin/${variant%% *}.spv")
    done
    files+=(shaders/glsl/*.glsl)
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${files[@]}"
    else
        shasum -a 256 "${files[@]}"
    fi
}

check_hashes() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum -c shaders/manifest.sha256
    else
        shasum -a 256 -c shaders/manifest.sha256
    fi
}

# The workgroup memory a shader declares has to fit what Vulkan guarantees,
# or the host has to gate the operator.
#
# A device that cannot hold a shader cannot create its pipeline, and the
# operator pipelines are all created up front -- so a shader the device
# cannot hold would take the **whole device path** down instead of the one
# operator declining. Vulkan only guarantees 16 KiB of workgroup memory, so
# a shader over that needs a gate.
check_workgroup_memory() {
    local shader="$1"
    # The operators whose shader needs more than 16 KiB. The shared operators
    # have a gate in `operator_workgroup_bytes` (src/vulkan/ops.rs), pinned to
    # the shader source by `the_gated_operators_shared_memory_matches_their_shaders`.
    # The external KV kernel is added on demand and gated by
    # `online_external_shared_bytes`; the two VoxLock tiles are gated by
    # `WIDE_TILE_SHARED_BYTES` in src/models/voxlock/gpu.rs.
    case "${shader##*/}" in
        attention_online.spv|attention_online_external.spv|attention_online_multi.spv|attention_online_multi_f16.spv|attention_online_compact.spv|attention_online_wide.spv|qwen35_attention.spv|qwen35_attention_online.spv|q8_matmul_tiled_dp4a.spv|q8_matmul_tiled_dp4a_transposed.spv|q8_matmul_tiled_dp4a_wide.spv|q8_matmul_tiled_dp4a_wide_add.spv|q8_matmul_tiled_dp4a_wide_add_transposed.spv|q8_matmul_tiled_dp4a_wide_transposed.spv|q4_k_weight_only_tiled.spv|voxlock_projection.spv|voxlock_batched_gemm_wide.spv)
            return 0
            ;;
    esac
    local bytes
    bytes=$(python3 "$root_dir/scripts/shader-workgroup-memory.py" "$shader" | cut -f1)
    if ((bytes > 16384)); then
        printf "%s: needs %s bytes of workgroup memory; Vulkan only guarantees 16384\n" \
            "$shader" "$bytes" >&2
        printf "  give the operator a gate (operator_workgroup_bytes in src/vulkan/ops.rs) or make the shader fit\n" >&2
        return 1
    fi
}

check_workgroup_limit() {
    local shader="$1" limit=64
    # Optional attention kernels check device limits before dispatch.
    # The tiled weight-only projection gives the slot a placeholder when the
    # device cannot run its 128-thread workgroup (q4_k_tiled_workgroup_supported).
    case "${shader##*/}" in
        attention_prepared_f16_fused.spv|f16_weight_only_tiled.spv) limit=128 ;;
        attention_scores_tiled.spv|attention_online.spv|attention_online_compact.spv|attention_online_wide.spv|qwen35_attention_online.spv|tessera_commit.spv|qwen35_recurrent_ssm.spv|float_matmul_small_wide.spv) limit=256 ;;
        attention_online_multi.spv|attention_online_multi_f16.spv) limit=512 ;;
        q4_k_weight_only_tiled.spv) limit=128 ;;
        float_matmul_tiled.spv) limit=128 ;;
        voxlock_lstm_gate4_f16.spv|voxlock_lstm_gate4_b8_f16.spv) limit=256 ;;
        voxlock_batched_gemm_wide.spv|voxlock_projection.spv|voxlock_band_norm.spv|voxlock_comm_norm.spv|voxlock_residual_add.spv|voxlock_cross_fuse.spv) limit=128 ;;
    esac
    spirv-dis "$shader" -o - | awk -v shader="$shader" -v limit="$limit" '
        $1 == "OpExecutionMode" && $3 == "LocalSize" {
            found = 1
            invocations = $4 * $5 * $6
            if (invocations > limit || $4 > limit || $5 > 1 || $6 > 1) {
                printf "%s: workgroup %sx%sx%s requires %s invocations; limit is %sx1x1 (%s invocations)\n", \
                    shader, $4, $5, $6, invocations, limit, limit > "/dev/stderr"
                failed = 1
            }
        }
        END {
            if (!found) {
                printf "%s: missing LocalSize execution mode\n", shader > "/dev/stderr"
                exit 1
            }
            if (failed) exit 1
        }
    '
}

case "${1:-check}" in
    update)
        for name in "${shader_names[@]}"; do
            compile_shader_or_keep "$name" "$root_dir/shaders/bin/$name.spv"
        done
        for name in "${spirv_shader_names[@]}"; do
            compile_shader "$name" "$root_dir/shaders/bin/$name.spv"
        done
        for variant in "${shader_variants[@]}"; do
            compile_variant "$variant" "$root_dir/shaders/bin/${variant%% *}.spv" || return
        done
        (cd "$root_dir" && hash_files) >"$manifest"
        ;;
    check)
        (cd "$root_dir" && check_hashes)
        temp_dir=$(mktemp -d)
        trap 'rm -rf "$temp_dir"' EXIT
        for name in "${shader_names[@]}"; do
            checked_in="$root_dir/shaders/bin/$name.spv"
            rebuilt="$temp_dir/$name.spv"
            spirv-val --target-env vulkan1.1 "$checked_in"
            check_workgroup_limit "$checked_in"
            check_workgroup_memory "$checked_in"
            if ! compile_shader_or_keep "$name" "$rebuilt" 2>"$temp_dir/$name.log"; then
                cat "$temp_dir/$name.log" >&2
                exit 1
            fi
            # A skipped rebuild leaves no `rebuilt` file: the checked-in binary
            # is the one under test, so there is nothing to byte-compare.
            if [[ -f "$rebuilt" ]]; then
                spirv-val --target-env vulkan1.1 "$rebuilt"
                compare_spirv_modules "$rebuilt" "$checked_in"
            fi
        done
        for variant in "${shader_variants[@]}"; do
            name="${variant%% *}"
            checked_in="$root_dir/shaders/bin/$name.spv"
            rebuilt="$temp_dir/$name.spv"
            spirv-val --target-env vulkan1.1 "$checked_in"
            check_workgroup_limit "$checked_in"
            check_workgroup_memory "$checked_in"
            compile_variant "$variant" "$rebuilt" || return
            spirv-val --target-env vulkan1.1 "$rebuilt"
            compare_spirv_modules "$rebuilt" "$checked_in"
        done
        for name in "${spirv_shader_names[@]}"; do
            checked_in="$root_dir/shaders/bin/$name.spv"
            rebuilt="$temp_dir/$name.spv"
            spirv-val --target-env vulkan1.1 "$checked_in"
            check_workgroup_limit "$checked_in"
            check_workgroup_memory "$checked_in"
            compile_shader "$name" "$rebuilt"
            spirv-val --target-env vulkan1.1 "$rebuilt"
            compare_spirv_modules "$rebuilt" "$checked_in"
        done
        ;;
    *)
        echo "usage: $0 [check|update]" >&2
        exit 2
        ;;
esac
