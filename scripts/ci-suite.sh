#!/usr/bin/env bash
# Run a set of test targets and rerun the tests that failed once.
#
# Usage: scripts/ci-suite.sh [extra test binary arguments]
#   CI_SUITE_TARGETS   the cargo target flags to test (default: "--lib --bins")
#   CI_SUITE_FEATURES  features to build with (default: none)
#   CI_LOG_DIR         where the logs go (default: target/ci-suite)
#
# The default target set is the package's **unit** tests: the library and
# every binary. `cargo test --lib` alone leaves the binaries' own
# `#[cfg(test)]` modules unrun, and that is not a small gap -- `src/main.rs`
# carries the CLI's dispatch tests (the architecture gates, the mode
# routing), and a broken one of them would reach main unnoticed.
#
# TODO-026 (closed 2026-12-13, see docs/develop/COMPLETED_NOTES.md 4.25):
# the suite used to have flaky tests -- they passed in isolation and only
# failed under the full parallel load -- so one failing run could not be
# trusted. The root cause was the *process-wide* GPU request: one test
# calling `enable_gpu()` moved every other concurrently running test onto
# the device, and the CPU bit-parity tests then compared device numerics
# against CPU references. It is fixed (thread-scoped request + a device
# lock), but the retry stays: a suite that is never run cannot catch a
# regression either, and a flaky test that comes back is worth seeing
# rather than silently retrying forever.
# This script runs the suite once and, when it fails, reruns each failed
# test in isolation: a test that fails twice in a row fails the job, a
# test that passes the second time is reported as flaky and does not block
# the merge.
set -uo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$root_dir"

log_dir=${CI_LOG_DIR:-target/ci-suite}
mkdir -p "$log_dir"

features=()
if [[ -n "${CI_SUITE_FEATURES:-}" ]]; then
  features=(--features "${CI_SUITE_FEATURES}")
fi

# The targets under test: the library's own test binary and every binary's.
# `CI_SUITE_TARGETS` overrides it -- the integration suite passes a long
# `--test <name>` list this way.
read -r -a targets <<< "${CI_SUITE_TARGETS:---lib --bins}"

suite_log="$log_dir/suite.log"
echo "::group::the whole suite"
# The extra arguments belong to the test binary, so they go behind the
# `--` that separates them from cargo's own options.
# shellcheck disable=SC2086
cargo test --locked "${targets[@]}" "${features[@]}" -- "$@" 2>&1 | tee "$suite_log"
suite_status=${PIPESTATUS[0]}
echo "::endgroup::"
if [[ $suite_status -eq 0 ]]; then
  exit 0
fi

# libtest lists the failed tests in its "failures:" section, one name per
# line, indented by four spaces. There are two "failures:" sections per
# binary: the first one is followed by the failing tests' stdout (which
# must not be read as names), the second one by the names themselves. The
# awk below therefore keeps a list only while the lines are indented by
# four spaces, and stops at the first line that is not -- the blank line
# that ends the list, or the stdout of a failing test.
#
# The names are not filtered by shape: a library test is `module::path::name`
# and an integration test is a plain function name, and both have to be
# rerunnable with `--exact`.
mapfile -t failed < <(
  awk '/^failures:$/ { inlist=1; next }
       inlist && /^    [^ ]/ { print $1; next }
       inlist { inlist=0 }' "$suite_log" |
    sort -u
)
if [[ ${#failed[@]} -eq 0 ]]; then
  echo "::error::the suite failed but libtest listed no failing test"
  exit 1
fi

echo "::warning::${#failed[@]} test(s) failed in the suite; rerunning them in isolation"
status=0
for test_name in "${failed[@]}"; do
  # `--exact` is a libtest flag, so it has to sit behind the `--`.
  cargo test --locked "${targets[@]}" "${features[@]}" -- --exact "$test_name" "$@" 2>&1 |
    tee "$log_dir/retry.log"
  if [[ ${PIPESTATUS[0]} -eq 0 ]]; then
    echo "::warning::$test_name is flaky: it failed in the suite and passed in isolation"
  else
    echo "::error::$test_name failed twice"
    status=1
  fi
done
exit $status
