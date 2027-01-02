#!/usr/bin/env bash
# The tests that only exist on aarch64, run on the emulator.
#
# Why an explicit list: a test module behind `#[cfg(target_arch =
# "aarch64")]` does not exist at all on an x86 runner -- the code it
# covers is not compiled there -- so the aarch64 job's emulator is the only
# place it can run. A module that nobody lists runs nowhere: that is how the
# F16, BF16, Q1_0 and K-quant NEON kernels, and the rope NEON test, came to
# have no test at all on the architecture they are written for.
#
# The list is checked against the tree: `scripts/aarch64_only_tests.py`
# prints every test module that only exists on aarch64, and the job fails
# when one of them is not covered by a filter here. Without that check a
# new aarch64-only module would join the NEON kernels and never run, which
# is the same gap this script exists to close.
#
# The check is one-directional on purpose. A filter is a **substring** of
# the test name in libtest, so one filter can cover two modules
# (`ops::kernel::f16::neon` also matches `ops::kernel::f16::neon_q8`), and
# the list also holds filters that name a single test in a module that
# exists everywhere. What has to hold is the other direction: every
# aarch64-only module is covered by something.
#
# The filters are matched the way libtest matches them -- a substring of
# the test name -- and the CI's own comment used to claim otherwise (that
# the `f32::neon` filter does not match `f32::neon_q8`), which is how that
# kernel came to be run twice under the emulator.
#
# Usage: scripts/ci-aarch64-suite.sh <aarch64 test binary>
#   CI_AARCH64_QEMU     the emulator (default: qemu-aarch64)
#   CI_AARCH64_SYSROOT  the -L sysroot (default: /usr/aarch64-linux-gnu)
#   CI_LOG_DIR          where the logs go (default: target/ci-aarch64)
set -uo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$root_dir"

test_bin=${1:-}
if [[ -z "$test_bin" ]]; then
  echo "usage: scripts/ci-aarch64-suite.sh <aarch64 test binary>"
  exit 2
fi

qemu=${CI_AARCH64_QEMU:-qemu-aarch64}
sysroot=${CI_AARCH64_SYSROOT:-/usr/aarch64-linux-gnu}

filters=()
# Every line of the list below is a filter -- the drift check matches each
# one against the emulator's test names, so a comment inside the list would
# read as a filter that matches nothing. Keep the notes above the list.
#
# The two grouped-rows tests carry the Q5_0 and Q5_1 fixtures. They are here
# because the four-row Q4_0 fast path only exists on aarch64
# (`scalar_q4_0_bytes` is `#[cfg(target_arch = "aarch64")]`): an x86 runner
# never enters it, so the grouped-rows tests cannot see a wrong block stride
# there, and without naming them the aarch64 job would not run them at all.
while read -r name; do
  [[ -n "$name" ]] && filters+=("$name")
done <<'LIST'
ops::kernel::bf16::neon
ops::kernel::f16::neon
ops::kernel::f32::neon
ops::kernel::f32::neon_q8
ops::kernel::q1_0::neon
ops::matmul::neon_tests::neon_dot_f32_matches_ggml_four_accumulator_reduction
ops::matmul::neon_tests::neon_f16_attention_dot
ops::matmul::neon_tests::prepared_rows_match_sequential_matmul_bits_and_reuse_storage
ops::matmul::neon_tests::prepared_group_matches_mixed_format_sequential_bits
ops::activation::gelu::tests::gelu_ggml_f16_approx
ops::attention_value
ops::capability::arm_tests
models::embeddinggemma2::vision::tests::batched_qk_scores_match_dot_f32
models::embeddinggemma2::vision::tests::head_major_attention_matches_pre_optimization_bits
ops::math::exp_exact
ops::math::tanh_exact
ops::quant::neon_k
ops::quant::neon_parity
ops::quant::iq_tables
ops::quant::kquant_i32_first
ops::rope::neox
LIST

# The drift check: every test module that only exists on aarch64 has to be
# covered by a filter above.
missing=$(
  while read -r module; do
    [[ -z "$module" ]] && continue
    covered=0
    for filter in "${filters[@]}"; do
      if [[ "$module" == *"$filter"* ]]; then
        covered=1
        break
      fi
    done
    [[ $covered -eq 0 ]] && echo "$module"
  done < <(python3 scripts/aarch64_only_tests.py)
)
if [[ -n "$missing" ]]; then
  echo "::error::these test modules only exist on aarch64, and no filter in scripts/ci-aarch64-suite.sh covers them:"
  printf '%s\n' "$missing" | sed 's/^/  /'
  exit 1
fi

log_dir=${CI_LOG_DIR:-target/ci-aarch64}
mkdir -p "$log_dir"

status=0
for filter in "${filters[@]}"; do
  log="$log_dir/$(printf '%s' "$filter" | tr ':' '_').log"
  echo "::group::$filter"
  RMI_REQUIRE_DOTPROD=1 "$qemu" -L "$sysroot" -cpu max "$test_bin" "$filter" --test-threads=1 2>&1 | tee "$log"
  code=${PIPESTATUS[0]}
  echo "::endgroup::"
  if [[ $code -ne 0 ]]; then
    # The annotation is the only part of a failed run that can be read
    # without the log, so it has to carry the names of the tests that
    # failed and the first panic: the log itself needs a token to fetch.
    failed_tests=$(
      awk '/^failures:$/ { inlist = 1; next }
           inlist && /^    [^ ]/ { print $1; next }
           inlist { inlist = 0 }' "$log" | sort -u | head -8 | paste -sd', '
    )
    panic=$(
      grep -A 4 -m1 -E "panicked at" "$log" |
        tr '\n' ' ' | tr -s ' ' |
        sed -E "s/thread '[^']*' panicked at/panicked at/" |
        cut -c1-300 | sed 's/^ *//; s/ *$//'
    )
    echo "::error::$filter failed under the emulator: ${failed_tests:-see the log}${panic:+ | $panic}"
    status=1
    continue
  fi
  # A filter that matches nothing is not an error for libtest, so it would
  # pass the job while testing nothing. That is the failure mode the drift
  # check cannot see, because a stale filter still covers a module that is
  # gone.
  if grep -qE '^test result: ok\. 0 passed; 0 failed; 0 ignored' "$log"; then
    echo "::error::$filter matched no test under the emulator: the filter is stale, or the module has no test left"
    status=1
  fi
done
exit $status
