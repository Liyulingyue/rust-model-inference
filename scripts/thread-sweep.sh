#!/usr/bin/env bash
# Measure how decode throughput scales with the thread count.
#
# The protocol matters more than the numbers here. A naive loop that runs
# every thread count in one block gives the first block the best turbo state
# and the last block the worst, which is enough to invent a curve that does
# not exist: on the machine this script was written for, the same
# configuration measured 48 t/s in one run and 21 t/s in another, and the
# cause was the P-core boost clock (4.2 GHz vs 3.0 GHz), not the thread
# count. So this script
#
#   * interleaves the thread counts: every round runs all of them in turn,
#     so a drift in the machine state hits every thread count equally,
#   * reports the maximum per thread count as the headline number, because
#     the noise is one-sided (contention, thermal, boost ramp-down) and the
#     fastest run is the one closest to the machine's real capability,
#   * prints the median and the minimum next to it, so a bimodal machine is
#     visible instead of hidden,
#   * samples the P-core frequency during each run, so a throttled run can
#     be recognised rather than mistaken for a scaling effect.
#
# Usage:
#   scripts/thread-sweep.sh <model.gguf> [max_tokens] [rounds] [threads...]
#
# Examples:
#   scripts/thread-sweep.sh models/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q2_K_L.gguf
#   scripts/thread-sweep.sh models/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf 128 6
#
# Environment:
#   RMI_BIN        inference binary (default target/release-fast/rust-model-inference)
#   RMI_PROMPT     prompt text (default: one English sentence)
#   RMI_FREQ=0     skip the frequency sampling

set -euo pipefail

MODEL=${1:?usage: scripts/thread-sweep.sh <model.gguf> [max_tokens] [rounds] [threads...]}
MAX_TOKENS=${2:-64}
ROUNDS=${3:-6}
shift $(( $# > 3 ? 3 : $# ))
THREADS=${*:-"1 2 3 4 6 8 10 12 14 16 18"}

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BIN=${RMI_BIN:-$ROOT/target/release-fast/rust-model-inference}
PROMPT=${RMI_PROMPT:-"The quick brown fox jumps over the lazy dog."}
SAMPLE_FREQ=${RMI_FREQ:-1}

if [ ! -x "$BIN" ]; then
  echo "no binary at $BIN -- build it with:" >&2
  echo "  cargo build --locked --profile release-fast --bin rust-model-inference" >&2
  exit 1
fi
if [ ! -f "$MODEL" ]; then
  echo "no model at $MODEL" >&2
  exit 1
fi

# The busiest core's current clock, not one fixed CPU: the pool's workers are
# placed by the scheduler, so a single CPU's frequency says little. Taking
# the maximum over all CPUs reports the clock the fastest running core
# actually got.
FREQ_FILES=(/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq)

read_max_freq() {
  local max=0 value
  for file in "${FREQ_FILES[@]}"; do
    [ -r "$file" ] || continue
    value=$(cat "$file" 2>/dev/null || echo 0)
    [ "${value:-0}" -gt "$max" ] && max=$value
  done
  printf '%s' "$max"
}

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

run_once() {
  # $1 = thread count. Prints "<t/s> <freq MHz>".
  local threads=$1
  local out freq=""
  if [ "$SAMPLE_FREQ" = 1 ] && [ ${#FREQ_FILES[@]} -gt 0 ]; then
    "$BIN" --model "$MODEL" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" \
      --threads "$threads" >"$TMP/out" 2>&1 &
    local pid=$!
    sleep 0.7
    freq=$(read_max_freq)
    wait "$pid" || true
    out=$(cat "$TMP/out")
  else
    out=$("$BIN" --model "$MODEL" --prompt "$PROMPT" --max-tokens "$MAX_TOKENS" \
      --threads "$threads" 2>&1 || true)
  fi
  local tps
  tps=$(printf '%s' "$out" | grep -oE 'Generation: [0-9.]+ t/s' | grep -oE '[0-9.]+' | head -1)
  [ -n "$tps" ] || tps=0
  printf '%s %s\n' "$tps" "$(( freq / 1000 ))"
}

echo "model:   $MODEL"
echo "tokens:  $MAX_TOKENS    rounds: $ROUNDS"
echo "prompt:  $PROMPT"
echo

# One line per run: "<threads> <t/s> <freq MHz>".
: >"$TMP/runs"
for _ in $(seq 1 "$ROUNDS"); do
  for threads in $THREADS; do
    read -r tps freq < <(run_once "$threads")
    printf '%s %s %s\n' "$threads" "$tps" "$freq" >>"$TMP/runs"
    printf '  threads=%-3s %6s t/s   fastest core %s MHz\n' "$threads" "$tps" "$freq"
  done
done

echo
printf '| threads | max t/s | median | min | fastest core MHz (min-max) |\n'
printf '| --- | --- | --- | --- | --- |\n'
for threads in $THREADS; do
  awk -v t="$threads" -v runs="$TMP/runs" '
    $1 == t { v[++n] = $2; f[n] = $3 }
    END {
      if (n == 0) exit
      for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) {
        if (v[j] < v[i]) { tv = v[i]; v[i] = v[j]; v[j] = tv }
        if (f[j] < f[i]) { tf = f[i]; f[i] = f[j]; f[j] = tf }
      }
      med = (n % 2) ? v[(n + 1) / 2] : (v[n / 2] + v[n / 2 + 1]) / 2
      printf "| %s | %.1f | %.1f | %.1f | %d-%d |\n", t, v[n], med, v[1], f[1], f[n]
    }
  ' "$TMP/runs"
done
