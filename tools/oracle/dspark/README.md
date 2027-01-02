# DSpark speculative decoding oracle record

Reference: pinned llama.cpp `b96806d` — the same commit the Qwen3.5 /
Qwen3.8 CPU oracle uses. Upstream entry point (from that build's
`llama-server --help`):

```sh
llama-server --model <target.gguf> \
  --spec-draft-model <sidecar.gguf> \
  --spec-type draft-dspark \
  --spec-draft-n-max 8
```

`--spec-draft-n-max` defaults to 3 upstream. The `llama-completion` CLI
form does not expose the speculative flags — only `llama-server` does.

## Artifacts

| Role | File (repo-relative) | Bytes | SHA-256 |
|---|---|---|---|
| target | `models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf` | 2,012,012,800 | `1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1` |
| sidecar | `models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf` | 491,066,752 | `82217c1d23dcdbeead2e68c79b448527cddd0d985f8a306d608c1b6bc39321bf` |

## What is verified

**PR #252** (merge commit `44527e5`), on Qwen3.5-2B Q8_0 + its DSpark
sidecar Q8_0:

- Draft tokens match `llama-server --spec-type draft-dspark` (b96806d)
  **token for token** on the same prompt.
- The speculative output equals the plain greedy decode **token for
  token**; the recorded CLI run committed 5 rounds with 14/40 drafts
  accepted.

**The HTTP entry follow-up** (same weights, this record):

- CLI `--dspark-model` and the runtime built by `--serve
  --dspark-model` produce **byte-identical** text for the same prompt,
  and both equal the plain greedy decode — the sidecar changes how many
  forward passes the tokens take, never which tokens come out. Pinned by
  the sentinel `cli_and_http_agree_on_dspark_speculative_decode`
  (`tests/cli_http_agreement.rs`, env `RMI_AGREEMENT_DSPARK`).
- Live smoke (`"Say hi to me"`, 24-token budget): both entries answer
  `Hello! 👋 How can I help you today?`; the CLI prints
  `[dspark] 11 rounds, 13/88 drafts accepted (14.8%)`. `temperature > 0`
  over HTTP returns `--dspark-model needs greedy decoding (temperature
  0)` instead of silently degrading.

## The device target path (Vulkan)

The DSpark round's **target** runs on the Vulkan device as well (the
sidecar's own weights stay on the CPU — they are a different model, and
the device path for them is a separate job).

What the device had to grow for it:

- **The per-layer capture.** The sidecar's encoder reads the target's
  hidden state at the *input* of the layers it names. The CPU path hands
  it that residual stream; the device path now captures the same stream
  at the end of the block below each named layer (`capture_after` on the
  device session, read back into the capture buffer the sidecar reads).
  A checkpoint whose residual stream lives in the MHC branch cannot be
  captured and stays on the host.
- **The row logits.** The verification reads the target's answer at every
  drafted position, so the device projects the whole batch at once. The
  `logits_rows` arena region is now requested per session instead of
  being tied to a checkpoint with a draft head — the sidecar brings its
  own draft, so a target without one still runs the verification.
- **The recurrent capture.** A rejected draft has to put the recurrent
  state back, and the device replays the state update from the captured
  projections instead of reading the layers' weights again. That capture
  is allocated on demand for the same reason (a target without a draft
  head never allocated it before).

Verified on the same weights (NVIDIA shared-memory device, `--compute vulkan`):

- **Session level** (`qwen35_dspark_speculative_decoding_matches_greedy_on_the_device`):
  the speculative tokens equal the **device's own** greedy tokens token
  for token — the two backends sum in a different order, so their greedy
  outputs differ in the last bits and the reference is the backend's own
  greedy, not the other backend's.
- **Acceptance parity**: the device run and the CPU run both commit
  `6/80` drafts over 10 rounds on the same prompt.
- **Live smoke, CLI and HTTP**: `--compute vulkan --dspark-model
  <sidecar>` answers `Hello! 👋 How can I help you today?` with
  `[dspark] 11 rounds, 13/88 drafts accepted (14.8%)` — the same numbers
  the CPU path logs for the same prompt.

**Run note (not a result)**: on this 2B model the device round is
*slower* than the CPU one — same host, prompt `The capital of France is`,
24-token budget, 8 rounds: decode 1.01–1.05 s / 7.6–7.9 t/s against
0.64–0.70 s / 11.4–12.4 t/s. That is the device's own per-row cost on a
small model, not the capture's: the **plain** text path on the same
prompt and weights shows the same ratio (device 23.6–24.5 t/s against
CPU 34.9–38.7 t/s, i.e. 0.61× where the DSpark round is 0.63×). The
capture itself costs five submission-and-readback boundaries per chunk
(the sidecar names `dflash.target_layers = [1, 6, 11, 16, 21]`), and
that does not show up beyond that ratio. The device path is there for
the models where the verification batch is worth a device; it is not a
speedup by itself, and on a 2B model `--compute cpu` is the faster
choice.

## The n-gram follow-up (`ngram-simple`, no sidecar)

The next speculative axis ported after the HTTP follow-ups: llama.cpp's
self-speculative `ngram-simple`, which needs **no second model** — the
committed token history drafts and the target verifies. Core in
`src/core/ngram.rs` (a line-by-line port of `common_ngram_simple_draft`
from the pinned `b96806d`, including its boundaries: position 0 is the
not-found sentinel, the backwards search skips the occurrence the round
sits on, `copy_max < size_n` and `cur_len <= n + m + 1` draft nothing),
rounds driven by `HybridSession::{ngram_speculative_step,
ngram_generate}` through the same batched-greedy verify + KV/recurrent
rollback as MTP / DSpark. Entries: CLI `--ngram-draft N` /
`--ngram-lookup N` and HTTP `--serve --ngram-draft N`
(`RuntimeOptions::with_ngram_draft / with_ngram_lookup`); the gates
mirror the DSpark shape (non-`qwen35`, stacking with `--mtp-draft` /
`--dspark-model`, a budget below the lookup size, `temperature > 0`,
image prompts — all explicit errors, no silent drops). The device path
is the one gate the DSpark sidecar no longer has: the n-gram rounds run
the same verify/rollback machinery, and that wiring is not done for them
yet.

Verified on the same Qwen3.5-2B Q8_0 target (no sidecar involved):

- **Session level** (`qwen35_ngram_speculative_decoding_matches_greedy`,
  env `RMI_QWEN35_MODEL` only): a repeating number-sequence prompt with
  lookup 4 / draft 4 commits 24 tokens in 5 rounds with **20/20 drafts
  accepted**, and the speculative tokens equal the plain greedy tokens
  token for token.
- **CLI/HTTP sentinel** (`cli_and_http_agree_on_ngram_speculative_decode`,
  env `RMI_AGREEMENT_MODEL`): CLI `--ngram-draft 4 --ngram-lookup 3`
  and the runtime built by `--serve --ngram-draft 4 --ngram-lookup 3`
  produce byte-identical text, and both equal the plain greedy decode.
- **Live smoke**: on a repeating prompt, both entries log
  `[ngram] 47 rounds, 1/8 drafts accepted (12.5%)` for a 48-token budget
  — one round committed two tokens. Acceptance is workload-dependent by
  construction (n-grams only recur in repetitive text); a
  counting/one-off prompt drafts nothing, which is upstream behavior.
- **Oracle side**: `llama-server --spec-type ngram-simple
  --spec-ngram-simple-size-n 4 --spec-ngram-simple-size-m 8` on the
  same target and request produces output **byte-identical** to the
  same server without speculative decoding — upstream's greedy-
  equivalence contract, the same one this port satisfies. The fresh
  cross-engine replay is blocked by the same chat-template difference
  as the DSpark round (see the next section); the port itself is pinned
  by the line-by-line reading plus the unit tests on every boundary.

## Why there is no fresh llama-server replay here

The two servers do not share a prompt builder: llama-server's default
chat template leaves thinking on and renders a 14-token prompt where this
repo's builder renders 16, so a fresh end-to-end replay would compare
two different prompts. PR #252's token-for-token parity was established
by feeding the same prompt to both stacks, and that conclusion stands;
re-deriving it through both HTTP fronts would first need a shared raw
prompt (this repo's server has no raw `/completion` endpoint), which is
out of scope for the entry-point wiring. The same barrier applies to the
n-gram round (the oracle above routes the same request into
`reasoning_content` under its template); what the n-gram replay could
still establish — the oracle's own greedy equivalence — was verified
instead, as recorded in the previous section.

## Reproduce

Run from the repository root; `--profile release-fast` matches the repo's
test convention.

```sh
# CLI and HTTP agreement (greedy + image cases ride the same sentinel file)
RMI_AGREEMENT_MODEL=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
RMI_AGREEMENT_DSPARK=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf \
cargo test --profile release-fast --test cli_http_agreement

# Sidecar load + end-to-end greedy parity (PR #252's oracle tests)
RMI_DFLASH_SIDECAR=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf \
RMI_DFLASH_TARGET=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
RMI_QWEN35_MODEL=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
cargo test --profile release-fast --lib -- --ignored dflash:: dspark

# CLI smoke
./target/release-fast/rust-model-inference \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --dspark-model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf \
  --prompt "Say hi to me" --n-gen 24 --temp 0

# HTTP smoke
./target/release-fast/rust-model-inference \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --dspark-model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-DSpark-Q8_0.gguf \
  --serve --host 127.0.0.1 --port 8080
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hi to me"}],"max_tokens":24,"temperature":0}'

# n-gram: session-level greedy parity (no sidecar env needed)
RMI_QWEN35_MODEL=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
cargo test --profile release-fast --lib -- --ignored qwen35_ngram

# n-gram: CLI/HTTP agreement sentinel
RMI_AGREEMENT_MODEL=models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
cargo test --profile release-fast --test cli_http_agreement \
  -- cli_and_http_agree_on_ngram

# n-gram: CLI smoke (repetitive prompt is where n-grams recur)
./target/release-fast/rust-model-inference \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --ngram-draft 8 --ngram-lookup 4 \
  --prompt "The sun rises in the east. The sun sets in the west. The sun rises in the east. The sun sets in the west. The sun rises in the" \
  --n-gen 48 --temp 0

# n-gram: oracle side (upstream greedy equivalence)
/tmp/opencode/llama_cli_build/bin/llama-server \
  --model models/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf \
  --spec-type ngram-simple --spec-ngram-simple-size-n 4 \
  --spec-ngram-simple-size-m 8 --ctx-size 0 --port 8766
```

Acceptance-rate caveat: the rates above are single-prompt smoke numbers
on a chatty prompt, not a benchmark; the sidecar's value shows up on
longer continuations.
