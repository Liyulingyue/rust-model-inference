# d3.1-nano

Status: **Experimental**. The standalone checkpoint is registered as
`d3_nano`; it is not `d3-turbo`, `d3-nano`, or a Vela3 adapter package. See
the [validation record](../../tools/oracle/d3_nano/validation.md) for the
current precision, media, and backend matrix.

The reference is [vllm-sr/d3.1-nano](https://modelscope.cn/models/vllm-sr/d3.1-nano).
Keep the checkpoint's `model.safetensors`, `readout.safetensors`, `config.json`,
`decision_config.json`, tokenizer, template, and preprocessors together. The
official `MODEL_MANIFEST.json` pins the files by SHA256:

- `model.safetensors`: 4,426,555,160 bytes, SHA256
  `93d72e7e2862a488b4950ecc668782cd2da48b196ee514ae1aa3c173fee2e4ef`
- `readout.safetensors`: 2,089,040 bytes, F32 `[255, 2048]`, SHA256
  `b7a500ca640cbb6d4b9a8862f9ccf5e4aa64f1d2169b9dc6b7fee3dbb4a8d971`
- `MODEL_MANIFEST.json`: SHA256
  `bae04993b12714284a0ea768cc4c5a682340a88c5da4bab1ba4aca4e655e2368`

The backbone is Qwen3.5-2B: 24 layers, hidden 2048, 8 query heads, 2 KV
heads, head dimension 256, FFN 6144, linear-attention heads 16 with key/value
dimension 128, context 262,144, and interleaved mRoPE `[11, 11, 10]`. The
model uses the `d3-code-readout-v1` protocol with 255 single-token answer
codes, `prefix_bidir` attention, last-token pooling, temperature 1, and an
F32 readout.

## Convert and run

The converter streams the single-file checkpoint and verifies every supplied
`modelscope-files.json` / `MODEL_MANIFEST.json`, including every present
`files` list and `files_sha256` / `files_bytes` table. A manifest without a
verification table is rejected:

```bash
python -m tools.converter.d3_nano.convert models/d3.1-nano \
  models/d3.1-nano-q8_0.gguf --type q8_0
```

Formats: `f32`, `f16`, `bf16`, `q8_0`, `q4_0`, `q4_1`, `q4_k`, `q5_k`, and
`q6_k`. Language-model matrices use the selected format; vision, norms,
convolution auxiliaries, and the readout remain F32. Existing outputs and
partial files are never overwritten. The converter also works on volumes
without hard links (for example ExFAT): it reserves the destination
exclusively and atomically replaces the reservation. If the replacement
fails, the empty reservation is removed instead of blocking later retries.

Save a request:

```json
{
  "state": "The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.",
  "questions": {
    "route": {
      "type": "choice",
      "instructions": "Which team should handle this request?",
      "criteria": {
        "returns": "Refunds, replacements and damaged deliveries",
        "billing": "Payments, invoices and charges",
        "technical": "Product setup and faults"
      }
    },
    "receipt": {
      "type": "noul",
      "instructions": "Does the customer have a receipt?"
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this request?",
      "criteria": ["Routine", "Soon", "Today"]
    }
  }
}
```

Run the original directory or a converted GGUF through either existing CLI
request mode:

```bash
rust-model-inference --model models/d3.1-nano \
  --system-one-request request.json --compute cpu --threads 8
rust-model-inference --model models/d3.1-nano-q8_0.gguf \
  --decision-request request.json --max-context 8192 --compute cpu --threads 8
```

Both request flags accept `-` for stdin. `--system-one-request` uses the
model's 262,144-token configured cap; `--decision-request` keeps the existing
8,192-token default unless `--max-context` is supplied. Over-limit questions
return `max_length_exceeded` and are never truncated.

## Capabilities and media

The checkpoint answers `choice`, `noul`, and `score` questions. Top-level
`images` and `videos` are shared by every question, including score questions.
Images precede videos and state text; videos are sampled at 2 fps, with at
least 4 and at most 32 frames, and the request budget is 16,384 video tokens.
Images use the 65,536–1,638,400 pixel budget; video frames use at most 200,704
pixels each.

`assets` references are supported only in the state. A reference in a
question's `instructions` or `criteria` returns
`invalid_question` with reason `question_images_unsupported`. This checkpoint
has no `systemone` block: `box` and `track` return `box_unsupported` /
`track_unsupported`, and a `score` question combined with `assets` follows the
official composed-runtime refusal. Direct top-level media with score is
supported.

The model does not generate text or stream decisions. `stream: true` is
rejected. Native decisions return zero output tokens.

## HTTP and JEV

```bash
rust-model-server --model models/d3.1-nano-q8_0.gguf \
  --host 127.0.0.1 --port 8000 --compute cpu --threads 8
curl --fail-with-body http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' --data-binary @request.json
```

`POST /v1/decide` is an alias and `/v1/decide/batch` accepts
`{"requests":[...]}`. JEV uses `--jev` on the CLI and `/v1/jev/score`,
`/v1/jev/grouped`, `/v1/jev/image`, and `/v1/jev/image_grouped` on the server.
HTTP callers may supply inline data URLs or remote URLs subject to the
server's existing remote-media policy; local files are CLI-only. Video
decoding requires `ffprobe` and `ffmpeg` on `PATH`.

## Backends

CPU inference uses the shared Qwen3.5 D3 graph, `ComputePool`, SIMD
projections, and shared normalization/softmax/recurrent kernels. The default
computation precision is F32 activations and accumulation even when weights
are stored in BF16, F16, or quantized blocks.

With `--features vulkan`, `--compute auto` distributes eligible matrix
projections to a real Vulkan device and falls back to CPU when no device is
available. `--compute vulkan` is strict: missing devices, compilation without
the feature, or a device failure abort the request instead of silently
reporting CPU success. Vision, recurrent scans, normalization, attention, and
small projections remain on the CPU, so this is a mixed path rather than full
device residency.

## Remaining limitations

- The strict F32 image checkpoint gate still reports intermediate RMSNorm
  failures from the shared F32 vision path, although final logits and product
  answers pass. See the validation matrix for the measured envelope.
- Whole-graph lossy checkpoints fail for `q4_0`, `q4_1`, `q4_k`, `q5_k` and
  `q6_k` (logits and argmax still pass); `q8_0` passes narrowly on the fixed
  fixture. These gates were not relaxed.
- Full format × media × backend coverage is still being completed; unrun
  combinations are marked in `tools/oracle/d3_nano/coverage.csv`.
- The implementation recomputes the shared prefix per question for numerical
  simplicity. `usage.input_tokens` counts the shared state once, but runtime
  cost is not yet cached like the official `StateOnce` path.
