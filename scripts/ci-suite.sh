#!/usr/bin/env bash
# Run a set of test targets and rerun the tests that failed once.
#
# Usage: scripts/ci-suite.sh [extra test binary arguments]
#   CI_SUITE_FEATURES  features to build with (default: none)
#   CI_LOG_DIR         where the logs go (default: target/ci-suite)
#
# The default target set is the package's **unit** tests: the library and
# every binary. `cargo test --lib` alone leaves the binaries' own
# `#[cfg(test)]` modules unrun, and that is not a small gap -- `src/main.rs`
# carries the CLI's dispatch tests (the architecture gates, the mode
# routing), and a broken one of them would reach main unnoticed.
#
# TODO-026: the suite has flaky tests -- they pass in isolation and only
# fail under the full parallel load -- so one failing run cannot be
# trusted. But a suite that is never run cannot catch a regression either.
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
targets=(--lib --bins)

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
# line, indented by four spaces.
mapfile -t failed < <(
  sed -n '/^failures:$/,$p' "$suite_log" |
    grep -E '^    [a-zA-Z_][a-zA-Z0-9_:]*::' |
    sed 's/^    //' |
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
