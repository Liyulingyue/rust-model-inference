#!/usr/bin/env bash
# The tests that live inside the examples.
#
# Why an explicit list: `cargo test` runs the library's tests, the
# binaries' tests and the integration tests -- it does **not** run an
# example's tests, because an example is a different kind of target. The
# unit suite job runs `--lib --bins`, so the 15 tests inside four examples
# were never compiled, let alone run, on any push.
#
# What the list buys: those tests are the checkers' own logic -- a
# tolerance comparison, a benchmark summary, an argument parser, the
# format summary of a device run. A broken one of them means the checker
# itself is wrong, and nothing else in the repository would notice: the
# checkers are the tools the device work is measured with.
#
# The list is checked against the tree, both ways: an example that grows a
# test and is not added here fails the job, and an example that is listed
# but has no test fails it too. Without the check, the gap would reopen
# silently the next time somebody adds a test to an example.
#
# The features are the union of what the four need: `Cargo.toml` gates the
# three Vulkan checkers with `required-features = ["vulkan"]`, and the
# fourth is happy with the same build.
set -uo pipefail

root_dir=$(cd "$(dirname "$0")/.." && pwd)
cd "$root_dir"

names=()
while read -r name; do
  [[ -n "$name" ]] && names+=("$name")
done <<'LIST'
prefill_bench
vk_check
vk_model_check
vk_ops_check
LIST

# The drift check. The target name of an example is its file stem, and the
# stem of `examples/<dir>/main.rs` is the directory's name.
#
# The pattern matches the attribute at the start of a line: a commented-out
# `// #[test]` is not a test, and a text match would take it for one --
# which would let an example that no longer has a test stay in the list
# and run zero tests without anybody noticing.
found=$(
  grep -lE '^[[:space:]]*#\[(test|tokio::test)\]' examples/*.rs examples/*/main.rs 2>/dev/null |
    sed -e 's|^examples/||' -e 's|/main\.rs$||' -e 's|\.rs$||' |
    sort -u
)
listed=$(printf '%s\n' "${names[@]}" | sort -u)

untested=$(comm -23 <(printf '%s\n' "$found") <(printf '%s\n' "$listed"))
if [[ -n "$untested" ]]; then
  echo "::error::these examples carry tests but are not in scripts/ci-examples-suite.sh:"
  printf '%s\n' "$untested" | sed 's/^/  /'
  exit 1
fi

stale=$(comm -13 <(printf '%s\n' "$found") <(printf '%s\n' "$listed"))
if [[ -n "$stale" ]]; then
  echo "::error::these examples are listed but carry no test; drop them from the list:"
  printf '%s\n' "$stale" | sed 's/^/  /'
  exit 1
fi

targets=()
for name in "${names[@]}"; do
  targets+=(--example "$name")
done

CI_SUITE_TARGETS="${targets[*]}" \
  CI_SUITE_FEATURES="${CI_EXAMPLES_FEATURES:-vulkan}" \
  scripts/ci-suite.sh "$@"
