# Dory chat and JEV replay (TODO-054)

## Reference and scope

The [NVIDIA GGUF model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF/blob/0963c8000791e77b2b1b49aa387d92a6da9988d6/README.md)
selects the [Dory llama.cpp fork](https://github.com/brianchmielNV/llama.cpp/tree/98a74c97ea09ac72f6ceda1559808fc0a2f447ce).
I used its chat renderer, tokenizer and CPU graph at that commit with the official
Q5_K_M file identified in [README.md](README.md). Both graphs used this GGUF's
four recurrent loops, `per_loop`, F32 KV, batch 32 and four threads. Generation
used temperature 0 and eight steps. The baseline was `b8f0d40f`. The model and
its tokenizer stayed fixed throughout. Dory itself does not provide JEV; the JEV
entries below exercise this repository's compatibility adaptation.

The [HF tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/ee517dd388a9b348890ae1e00dacc5eb4d0c750d/tokenizer.json)
and [HF template](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/blob/ee517dd388a9b348890ae1e00dacc5eb4d0c750d/chat_template.jinja)
provide a second check on the input. The training mask delimiters in the HF
file produce no text. I rendered both templates with Jinja2 3.1.6 and encoded
the results with `tokenizers` 0.23.2. All 24 prompts and ID sequences matched
`common_chat_templates_apply` and `llama_tokenize` with special-token parsing
enabled. The eight inputs were the sky question below, the same question with
a system instruction, two multi-turn histories with and without previous
thinking, whitespace and multilingual text, literal thinking markers, `Hello`
and `Say hi to me`. Each ran with the toggle absent, true and false.

## Complete prompts

Here `\n` denotes one line feed. Each line is a complete prompt. The first two
lines are the old CLI and HTTP defaults. The last two are the reference default
(also explicit true) and explicit false.

```text
<|im_start|>user\nWhat color is the sky?<|im_end|>\n<|im_start|>assistant\n
<|im_start|>user\nWhat color is the sky?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat color is the sky?<|im_end|>\n<|im_start|>assistant\n<think>\n
<|im_start|>system\n<|im_end|>\n<|im_start|>user\nWhat color is the sky?<|im_end|>\n<|im_start|>assistant\n<think></think>
```

The corresponding token IDs in the same order are

```text
[10,3263,1010,7493,4558,1395,1278,21283,1063,11,1010,10,1503,19464,1010]
[10,3263,1010,7493,4558,1395,1278,21283,1063,11,1010,10,1503,19464,1010,12,1267,13,1267]
[10,25708,1010,11,1010,10,3263,1010,7493,4558,1395,1278,21283,1063,11,1010,10,1503,19464,1010,12,1010]
[10,25708,1010,11,1010,10,3263,1010,7493,4558,1395,1278,21283,1063,11,1010,10,1503,19464,1010,12,13]
```

`<|im_start|>` is 10 and `<|im_end|>` is 11 (EOS). `<think>` and `</think>`
are 12 and 13. A single LF is 1010 and two consecutive LFs are 1267.
`<s>` has ID 1. The explicit GGUF value `add_bos_token=false` wins over the
`pixtral` default. No prompt starts with 1. No extra EOS follows the assistant
prefix. The template supplies an empty system turn when the user omits it.
In the history case the prior assistant's `<think>2=1+1</think>2` becomes
`<think></think>2`. The full history and its 41 IDs are pinned by
[cli_http_agreement](../../../tests/cli_http_agreement.rs).

## Numerical and generation comparison

I recorded the prefill input IDs and `result_output` in each process, using a
temporary trace at `DoryModel::prefill` on the baseline. Each row compares
all 131072 first-step logits at the last input position with the reference
for the requested mode. Relative L2 is `||actual-reference||₂/||reference||₂`.
The last column counts matching greedy IDs by position in two independent
continuations. A different sampled token changes the history
at the next step, so first-step errors isolate the effect of the prompt.

| Frontend | Thinking requested | Input tokens | Relative L2 | Max absolute error | Greedy matches |
|---|---|---:|---:|---:|---:|
| Old CLI | default | 15 | 1.184532 | 11.768985 | 1/8 |
| Old HTTP | default | 19 | 1.188696 | 11.373856 | 2/8 |
| Old HTTP | true | 15 | 1.184532 | 11.768985 | 1/8 |
| Old HTTP | false | 19 | 0.505083 | 6.603583 | 8/8 |
| Fixed CLI and HTTP | default | 22 | 0 | 0 | 8/8 each |
| Fixed CLI and HTTP | true | 22 | 0 | 0 | 8/8 each |
| Fixed CLI and HTTP | false | 22 | 0 | 0 | 8/8 each |

For all six fixed runs, every embedding and every one of the eight
full-vocabulary logits vectors was byte-identical to the corresponding
reference. The HTTP false case used `chat_template_kwargs.enable_thinking`.

On the old CLI, `--jinja` alone supplied `false` to the template. The first
step matched the reference with thinking disabled. The old HTTP server with
`--jinja` retained the template default and matched all eight steps with
thinking enabled. Replaying the **old input** for each frontend through the
same NVIDIA graph also reproduced its eight old logits vectors exactly.
This isolates the difference to prompt construction.

| Prompt | Eight greedy IDs | Decoded text |
|---|---|---|
| Old CLI default | `1784 21283 10249 10991 3184 1278 3950 3964` | `The sky appears blue during the day due` |
| Old HTTP default and reference off | `1784 21283 1395 12837 1603 23493 1438 3184` | `The sky is typically **blue** during` |
| Reference default / on | `1784 3330 1395 16798 1429 7493 4558 1395` | `The user is asking "What color is` |

I replayed three rendered prompts through the graph, including the evaluation
after the last sampled token. All 21,093 tensor pairs matched byte for byte on
this CPU. The original 1% gates on relative L2 and scaled maximum absolute
error still apply to lossy operations. ID sequences and embedding bytes
must match exactly.

| Prompt | Embeddings | Layer outputs | Final norms | Logits | Max relative L2 | Max absolute error |
|---|---:|---:|---:|---:|---:|---:|
| Sky, default | 30 | 5760 | 9 | 9 | 0 | 0 |
| Sky, off | 30 | 5760 | 9 | 9 | 0 | 0 |
| History with system message, off | 49 | 9408 | 10 | 10 | 0 | 0 |

For the 41-token history, the HTTP response to `Plus 3?` was `5` with
`finish_reason=stop`. Both generated IDs (`1053`, then EOS `11`) and both
logits vectors matched the reference. The HTTP usage reported one output
token. Only the fixed-length graph replay continued beyond EOS.

I also compared the production prompt builders with the pinned renderer.
For 12 single-user cases, all 60 CLI comparisons matched the complete
prompt and IDs (default, `auto`, `--jinja`, explicit GGUF template file and
HF template file overriding `--chat-template none`). The raw and `chatml`
overrides retained their respective formats. The HTTP builder matched all
24 cases with and without a cached template (48 comparisons).

The live `/v1/messages/count_tokens` route matched all 24 reference prompts,
IDs and counts in each of four configurations (default, `--jinja`, GGUF
template file and HF template file). A separate file with a different default
exercised the same 24 cases. Removing the file after startup preserved all
results. A top-level toggle won over conflicting `chat_template_kwargs`.
Bad toggle types, tool declarations, tool history and PNG inputs returned HTTP
400. Both binaries rejected missing or malformed template files.

For live generation, the prompts, IDs, first two logits vectors and output
matched for streaming chat completions (off), `/v1/messages` (default) and
`/v1/responses` (off). CLI runs with `--jinja` and `--chat-template-file`
matched the default reference prompt and first output step.

The `cli_http_agreement` test also compared greedy continuations for
`Say hi to me` with a 24-token limit across all three thinking settings.
For the interactive CLI, I matched its F16 KV with `RMI_DORY_KV=f16` on
the reference. The default matched 24/24 steps. With `--no-thinking` both
returned `Hello! How can I help you today?` followed by EOS (10/10 steps).
All 34 full logits vectors had zero absolute error.

## JEV and device selection

For the [usage example](../../../docs/usage/dory.md), both frontends supplied
78 tokens ending in the assistant role followed by LF. The scorer reads the
logits at position 77. Passing this exact scoring prompt to the raw oracle
with `N_PREDICT=0` gives the following label logits and softmax over the three
candidates.

| Label | Token | Logit | Reference probability |
|---|---:|---:|---:|
| A (Blue) | 1065 | 10.292716 | 0.91468462 |
| B (Green) | 1066 | 7.629237 | 0.06375834 |
| C (Red) | 1067 | 6.544839 | 0.02155705 |

Both frontends matched all 78 input embeddings before and after the fix.
All 131072 logits at the scoring position matched the raw oracle on CPU.
The FP32 label probabilities differed from the independently calculated
values by at most `9.77e-8`. Both selected Blue.

I repeated this question with `--jev-block color` before the options and `/v1/jev/grouped`
(one block with the same options). The grouped scorer uses a distinct
73-token prefix. Before and after the fix, both frontends matched the
reference's entire logits vector at position 72. The grouped probabilities were
`0.82636373`, `0.16616045` and `0.00747583` (maximum error about `4.42e-8`).

On Apple M4 with MoltenVK, the device supports FP16 and lacks FP64. Before the
fix the log reversed these flags and reported `backend=partial mode=jev` even
though Dory rejected strict Vulkan at session creation. Both CLI and HTTP now
report the actual `shaderFloat64` requirement for single and grouped JEV,
without the partial-path warning. With `--compute auto`, both single scorers
logged `scope=dory backend=Cpu rows=78` and reproduced the CPU scores.
This host cannot verify Dory GPU execution.

As a control, Qwen3-0.6B Q8_0 logged `scope=resident_decoder backend=Vulkan`
for the same JEV question on both frontends. The spurious partial warning
disappeared and all three probabilities stayed unchanged. On Qwen2.5-0.5B
Q4_0, the CLI still warned about the incomplete path. This check used
`RMI_COMPUTE_TRACE=1` and, for the Qwen3 trace, `RMI_PARITY_FILTER=qwen3.resident_logits`.

## Reproduce

From the repository root, build the pinned oracle as in [README.md](README.md)
and set `RMI_DORY_Q5_MODEL` to the verified Q5_K_M path. Choose a fresh trace
directory for each run. To test the other mode add `"enable_thinking":false`
to the JSON object.

```sh
export RMI_DORY_THREADS=4 RMI_DORY_KV=f32 RMI_DORY_BATCH=32 RMI_DORY_N_PREDICT=8
d=$(mktemp -d "$PWD/target/dory-chat.XXXXXX")
printf '%s' '{"messages":[{"role":"user","content":"What color is the sky?"}]}' > "$d/request.json"
RMI_PARITY_TRACE="$d/oracle.jsonl" \
  target/dory-oracle-strict/build/bin/llama-eval-callback \
  "$RMI_DORY_Q5_MODEL" "$d/request.json" "$RMI_DORY_N_PREDICT" --chat
RMI_DORY_PROMPT_FILE="$d/oracle.jsonl.prompt.txt" RMI_PARITY_TRACE="$d/rust.jsonl" \
  cargo test --locked --profile release-fast --features parity-trace \
  --test dory_q5_k_m dory_q5_reference_trace -- --ignored --exact --nocapture
.venv/bin/python tools/oracle/dory/check.py \
  "$d/oracle.jsonl" "$d/rust.jsonl" --report "$d/report.json"
RMI_AGREEMENT_MODEL="$RMI_DORY_Q5_MODEL" \
  cargo test --locked --profile release-fast --test cli_http_agreement -- --test-threads=1
```

The first replay checks the graph using the reference prompt. The integration
test checks the actual prompt builders separately and compares the CLI process
with the HTTP runtime. For a live request, compile both binaries with
`--features parity-trace`. Set `RMI_PARITY_FILTER=prompt_ids,result_output`
and `RMI_PARITY_TRACE` to a fresh file for each process, then use the
[CLI and HTTP examples](../../../docs/usage/dory.md) with the same toggle.
Compare `prompt_ids` with the oracle and align `result_output` by token
position. A frontend stops at EOS and does not evaluate its last sampled token.
The reference harness always evaluates the specified number of steps.

For the JEV example use raw mode. Keep the spaces in the candidate JSON and
the final LF after `assistant`. Read indices 1065–1067 of the `result_output`
float32 vector at position 77 and normalize just these three logits.

```sh
cat > "$d/jev.txt" <<'EOF'
<|im_start|>system
Answer the question using the supplied context and candidate answers. Select the single best answer. Reply with only its letter label.<|im_end|>
<|im_start|>user
{"context": "A blue ball on grass", "question": "What color is the ball?", "candidates": {"A": "Blue","B": "Green","C": "Red"}}<|im_end|>
<|im_start|>assistant
EOF
RMI_DORY_TRACE_FROM=77 RMI_PARITY_TRACE="$d/jev.jsonl" \
  target/dory-oracle-strict/build/bin/llama-eval-callback \
  "$RMI_DORY_Q5_MODEL" "$d/jev.txt" 0
.venv/bin/python - "$d/jev.jsonl" <<'PY'
import json, math, struct, sys
from pathlib import Path
rows = map(json.loads, Path(sys.argv[1]).read_text().splitlines())
row = next(x for x in rows if x["name"] == "result_output" and x["step"] == 77)
logits = struct.unpack_from("<3f", Path(row["binary_path"]).read_bytes(), 1065 * 4)
weights = [math.exp(x - max(logits)) for x in logits]
for label, logit, weight in zip("ABC", logits, weights):
    print(label, logit, weight / sum(weights))
PY
```
