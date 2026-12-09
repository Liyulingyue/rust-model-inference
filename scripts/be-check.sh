#!/usr/bin/env bash
# Compile the crate for a big-endian target.
#
# The byte-order defense in the F32 kernel is split into a `little` and a
# `big` branch, and the `big` branch is dead code on every little-endian
# host, so nothing else ever compiles it. This script is the local
# counterpart of the CI job `bigendian`: it type-checks the crate for
# s390x, so a mistake in that branch fails here instead of on a
# big-endian machine that nobody has.
#
# Two traps, each of which costs an hour:
#
#   * The target's rust-std has to be built by the same rustc as the one
#     that checks the crate. `rustup target add` resolves the target
#     component through the *channel* manifest, so on a host whose
#     default toolchain is older than the current channel it installs the
#     newer std, and every crate then fails with "found crate `core`
#     compiled by an incompatible version of rustc" (E0514). This script
#     therefore picks the installed toolchain that actually has the
#     target, not the default one.
#
#   * `ring` (through reqwest's rustls) compiles C for the target, so a C
#     cross compiler has to be in place. `s390x-linux-gnu-gcc` is the
#     straightforward way; where it is missing, clang can stand in, but it
#     then needs the target's libc headers, which the host's own multiarch
#     directory provides. That is good enough for a type check and for
#     nothing else: never run the result.
#
# Usage:
#   scripts/be-check.sh [cargo check flags...]
#
# Examples:
#   scripts/be-check.sh
#   scripts/be-check.sh --features vulkan,parity-trace
#
# Environment:
#   BE_TARGET    target triple (default s390x-unknown-linux-gnu)
set -euo pipefail

TARGET="${BE_TARGET:-s390x-unknown-linux-gnu}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# The toolchain that has the target installed. The default toolchain is
# the wrong answer whenever it is older than the channel's std.
toolchain=""
for candidate in "${RUSTUP_HOME:-$HOME/.rustup}"/toolchains/*/lib/rustlib/"$TARGET"; do
    [ -d "$candidate" ] || continue
    toolchain="$(cd "$(dirname "$candidate")/../.." && pwd)"
    break
done
if [ -z "$toolchain" ]; then
    echo "no installed toolchain has $TARGET; run:" >&2
    echo "  rustup target add $TARGET" >&2
    echo "(with the toolchain whose rustc matches the std you want)" >&2
    exit 1
fi

echo "target:   $TARGET"
echo "toolchain: $toolchain"
"$toolchain/bin/rustc" --version

# A C compiler for the target: the cross gcc if it is there, clang
# otherwise. The repository's `-C target-cpu=native` describes the host,
# not the target, so it has to be overridden.
export RUSTFLAGS="-C target-cpu=generic"
export RUSTC="$toolchain/bin/rustc"

if command -v "${TARGET%%-*}-linux-gnu-gcc" >/dev/null 2>&1; then
    export CC_"${TARGET//-/_}"="${TARGET%%-*}-linux-gnu-gcc"
else
    if ! command -v clang >/dev/null 2>&1; then
        echo "no s390x cross gcc and no clang; install one of them" >&2
        exit 1
    fi
    multiarch=""
    for dir in /usr/include/*-linux-gnu; do
        [ -d "$dir" ] && multiarch="$dir" && break
    done
    if [ -z "$multiarch" ]; then
        echo "no multiarch libc headers under /usr/include; clang has nothing to include" >&2
        exit 1
    fi
    # The glibc headers pick their word size from the architecture macro,
    # so the host's own architecture has to be declared for the target.
    arch="$(basename "$multiarch" | cut -d- -f1)"
    export CC_"${TARGET//-/_}"="clang"
    export CFLAGS_"${TARGET//-/_}"="--target=$TARGET -I$multiarch -D__${arch}__ -Wno-everything"
    echo "C compiler: clang --target=$TARGET (headers from $multiarch)"
fi

exec "$toolchain/bin/cargo" check --locked --target "$TARGET" --lib "$@"
