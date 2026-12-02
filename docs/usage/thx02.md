# THX-02 decisions

THX-02 uses a joint decision pipeline rather than the text generation API.
The implementation and current verification limits are recorded in
[the validation matrix](../../tools/oracle/thx02/validation.md).

Use the existing executable with a converted model and a JSON request:

```sh
cargo run --locked --profile release-fast --bin rust-model-inference -- \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/THX-02/THX-02-F32.gguf \
  --decision-request request.json --compute cpu --threads 4
```

`--decision-request -` reads the request from stdin. The result is one JSON
object on stdout. `--decision-thinker thinker.gguf` supplies an optional merged
thinker checkpoint; the request controls thinking. `--max-context` caps the
encoded request. Generation, media and other task flags conflict with this
mode; put native task inputs in the request instead.

```json
{
  "state": {"message": "The package has arrived."},
  "questions": {
    "intent": {
      "type": "choice",
      "instructions": "Choose the best intent.",
      "criteria": {"delivery": "Delivery update", "billing": "Billing question"}
    },
    "delivered": {
      "type": "noul",
      "instructions": "Has delivery completed?",
      "criteria": {"false": "Delivery is incomplete", "true": "Delivery has completed"}
    },
    "urgency": {
      "type": "score",
      "instructions": "Rate urgency.",
      "criteria": ["low", "medium", "high"]
    }
  },
  "images": [],
  "think": false,
  "tta": 1,
  "return_thoughts": false
}
```

`state` and instructions may contain JSON. Image strings may be local paths
or data URLs in CLI requests. The CLI validates image bytes and converts local
files to data URLs before constructing the model; CLI image URLs never trigger
network access. Thinking accepts `false`, `true` or `"auto"`;
TTA accepts 1–8. Choice probabilities use the supplied option names. Score
probabilities use zero-based level indices, with a legend and expected index.
Noul returns the probability of the true criterion.

Start the existing server with the same model:

```sh
cargo run --locked --profile release-fast --bin rust-model-server -- \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/THX-02/THX-02-F32.gguf \
  --host 127.0.0.1 --port 8080 --threads 4

curl http://127.0.0.1:8080/v1/decide \
  -H 'Content-Type: application/json' --data-binary @request.json
```

The server selects the decision backend only for `general.architecture=thx02`.
It exposes `POST /v1/decide` and `POST /v1/decide/batch`; chat and completion
routes are absent. Batch requests contain `{"requests":[request1,request2]}`
and return `{"model":"THX-02","results":[result1,result2]}`. Every batch
item is validated before any model execution. The endpoints do not stream.
Both CLI and HTTP reject `stream` values other than `false`; omit the field
for ordinary requests.
Malformed requests and images return 400, concurrent model requests return
429, and model execution failures return 500.

HTTP image strings must be data URLs. Remote HTTP/HTTPS URLs are also
available with `--allow-remote-images`, under the shared download size,
timeout, redirect and public-address checks. HTTP requests cannot open local
files, including `file://` URLs.

## Decision or JEV

Both shapes reach the same engine; they differ in the protocol, not in the
model. Pick by what the caller already has:

| | Native decision | JEV |
|---|---|---|
| Request | one **state** plus **several** typed questions (`choice`, `noul`, `score`) in one JSON object | one question per request (`--jev-question`), with `--jev-multi` for paired choices and `--jev-block` for grouped blocks |
| Output | every question's full probability distribution, its type, and the `noul`/`score` value | `JevResult`: the chosen label or score with its probability |
| Entry points | `--decision-request`, `POST /v1/decide`, `POST /v1/decide/batch` | `--jev`, `POST /v1/jev/score`, `/v1/jev/grouped`, `/v1/jev/image`, `/v1/jev/image_grouped` |
| Extras | TTA (1-8) and the optional thinker checkpoint | none; JEV always runs `think:false` |

The native request is the richer one: it can ask several questions about one
state in a single forward pass, and its question order, option order and
readout markers are part of the published protocol, so they are exact. JEV is
the cross-model scoring contract shared with the other models, and THX-02
answers it through the same routes as every other model.

Use the native request when the caller has a state and a set of questions, or
when it needs TTA or a thought. Use JEV when the caller already speaks the
shared scorer interface and only needs one question answered.

The existing JEV input forms are also available:

```sh
cargo run --locked --profile release-fast --bin rust-model-inference -- \
  --model /Users/gouzi/Documents/git/rust-model-inference/models/THX-02/THX-02-F32.gguf \
  --jev --jev-context 'The package arrived.' \
  --jev-question 'Choose the topic' --jev-option delivery --jev-option billing \
  --jev-output json
```

Single, binary, numeric score, paired `--jev-multi`, and `--jev-block`
questions map to the same native decision engine. `--image path.png` supplies
an image without a separate `--mmproj`. Numeric JEV candidates retain their
original values when computing the expected score. `--jev-output json`
prints one result per line; text output prints the same results with
indentation. The server exposes the corresponding `/v1/jev/score`,
`/v1/jev/grouped`, `/v1/jev/image` and `/v1/jev/image_grouped` shapes. Image
routes use `image_url`; grouped routes use `mode: "multi_select"` or
`"block_choice"`. Model-calibrated probabilities are used directly; generation
temperature is not an input to these routes. JEV always uses `think:false`,
even when a thinker checkpoint is supplied.

## 验证证据与计时

The original F16 thinker image check failed at logits max_abs `0.143157`.
An isolated native GELU-rounding intervention identified the shared precision
mismatch. With F32 GELU, the CPU eight-step check passes at max_abs `0.005537`
and RMSE `0.001070`; Vulkan passes at `0.005391 / 0.001267`. Both retain exact
prompts, IDs, positions and greedy tokens;
the unchanged F16 limits are `0.04 / 0.01`. Old failed outputs are retained.
See the validation record for the device and public-entry reruns.

The real legacy Qwen3.5-0.8B BF16 + F16 mmproj CPU sample retained its input
IDs and printed first five visual values. The saved baseline used sampling
without a fixed seed, so generated words cannot establish deterministic parity.
Full legacy visual arrays/logits and every shared caller were not compared;
this is a regression limitation, not a numerical pass claim.

Same-host timings and their limitations are recorded in
[performance.json](../../tools/oracle/thx02/performance.json). Cold upload and
warm operator-cache probe times are kept separate; probe warmup is not an HTTP
latency claim. Full context, quality benchmarks and other devices require separate
validation.

Observed Q8_0 timings on the M3 Max, four threads (seconds, nonisolated):

| Input | Rust CPU | Rust Vulkan | Official CPU with native input QDQ |
| --- | ---: | ---: | ---: |
| 151 text tokens, warm | 6.279 | 3.721 | 4.135 |
| 123 text tokens, warm | 4.410 | 2.875 | 3.959 |
| 168 tokens / one image, cold vision, corrected F32 GELU | 8.945 | 16.260 | 7.416 |

The corrected image call submitted 26,084 device operations. It is the first
case in separate processes, while the reference image followed text cases;
cache differences and concurrent work limit this comparison. Historical image
timings are retained in `performance.json`. Dispatch/transfer overhead in
the shared vision path needs work; these timings also exclude Engine construction
and are not isolated benchmark results. Q8_0's logit gate failed, independently
of these performance observations.
