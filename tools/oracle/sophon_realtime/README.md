# Sophon-Realtime-32B-Tag

**Experimental, partial adaptation.** Independent comparisons cover Thinker logits, vision and audio projections, Talker logits and short speech. The lossless vision export passes nine CPU CLI/HTTP image checks with Q8_0 Thinker and F16 KV. Native RADV replays also cover timed video, mixed media, realtime audio and camera input, and session resume. The [validation record](validation.md), [coverage matrix](coverage.json) and [usage guide](../../../docs/develop/SOPHON_REALTIME.md) give the measured combinations and remaining checks.

The generated JSON reports are available in the [validation snapshot](https://github.com/gouzil/rust-model-inference/tree/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime).

Read-only references: Sophon `541d83c29ca68dd5235d2e344a2b72d29e6299c2` and DuplexJev `b851ea57ba48b351bb9381d6c16d6d10619a9d6b`. ModelScope file identities are in [modelscope-files.json](modelscope-files.json), revision `990d6a74bbf15c1765a6f7736fa839f423fd5b59`.

The original CPU/F32-KV records show passes for F32/F16/BF16 and failures for Q8_0/Q4_0/Q4_1/Q4_K/Q5_K/Q6_K under the original block gates. The latest Q4_K CPU retest on 31664 passes all eight logits rows and greedy predictions with full-precision activations and the same `0.03` rRMSE gate. CPU and Auto fallback also pass public text CLI, batch/SSE and both JEV modes. The historical replacement-host Q6_K run has greedy agreement 8/8, seven numerical failures, max rRMSE `0.1524552110` and minimum cosine `0.9883425540`. [F32-KV retest](validation.md#2026-12-02-native-q4_k-f32-kv)

The original Q6_K/F16-KV run on port 31344 lost SSH before its reference result could be collected. Port 35709 independently verifies eight Q6_K/F16-KV logit rows and greedy IDs on CPU, Auto and strict Vulkan with F32 activations. Its worst rRMSE is `0.00133014` against `0.03`. The F32-KV runtime-QDQ measurements above are historical. [RADV Thinker verification](validation.md#2026-12-01-radv-packed-thinker-submissions)

## Asset locations

Download on the inference host. The source supports direct remote ModelScope HTTPS downloads, so neither a Mac model cache nor an intermediate Mac weight file is necessary. Check the filesystem backing `models/`, not just `/`: the validation host's workspace has a separate capacity cap, so GGUF exports use a `models/` symlink backed by its larger remote filesystem.

If only the laptop can reach an individual file, stream bytes over SSH with shell `pipefail` and verify the manifest's size and hash on the remote host **before** renaming the remote `.partial` file. For example, after filling in the pinned URL and destination:

```sh
set -o pipefail
curl --fail --location "$MODELSCOPE_PINNED_URL" |
  ssh "$REMOTE" 'cat > /path/to/checkout/models/source/file.partial'
ssh "$REMOTE" 'sha256sum /path/to/checkout/models/source/file.partial'
```

The initial validation downloaded 64 selected files directly to the remote host (42,318,478,677 bytes); redundant ONNX flow/batch-tokenizer copies and the documentation image were not required. After that host was retired, the Q6_K recovery downloaded the 16 thinker shards and six small files, then the separately indexed `thinker/visual.safetensors` required by the existing reader: 23 files, 35,935,130,322 bytes, all size/SHA256 checks passing on replacement port 31344. The first missing-visual conversion failure remains recorded separately. Historical component reports retain their original host/artifact identities. Those historical remote runs stored no model weights on the laptop. For the authorized 2026-11-19 M3 Max follow-up, source and converted files use `/Users/gouzi/Documents/git/rust-model-inference/models/`, with pinned revision and size/SHA256 checks.

## Independent thinker oracle

The reference uses upstream `gguf` to decode the exported file and Transformers Qwen3-VL to execute it with F32 arithmetic. Use `--activation weight-only` for the current thinker. This keeps the inputs of packed projections in F32 and applies the standard F16 rounding to F16 projections. Use `--activation runtime` to reproduce the older projection input QDQ. For an F16 KV trace, pass `--kv f16` to round the queries, keys, values and normalized attention probabilities to F16 before their dot products.

```sh
.venv/bin/python -m unittest tools.oracle.sophon_realtime.test_oracle
.venv/bin/python -m tools.oracle.sophon_realtime.oracle \
  --model-dir models/Sophon-Realtime-32B-Tag \
  --gguf models/Sophon-Realtime-32B-Tag-GGUF/thinker-F32.gguf \
  --output target/sophon/oracle-f32 --steps 8 --threads 8 --kv f32 --activation weight-only
```

For a Rust `parity-trace`, pass `--rust-trace target/sophon/cpu.jsonl`. Prompt IDs must match the official tokenizer/template exactly. Eight steps compare the prompt-end prediction and seven teacher-forced continuation predictions. With `--reference-execution full-prefix`, one 22-token causal forward supplies those eight rows for the retained 15-token prompt. It supports both KV formats, decodes each layer on demand, releases it after the forward, and reports zero decoded-weight scratch bytes. Its forward timer includes the streamed layer decode. Use the predeclared gates in `validation.md`, retain greedy margins, and locate the first checkpoint divergence if they fail. Use a new output directory for each run.

For the RADV K-format text fixture, use `--prompt '你好，请简短介绍自己。' --temperature 0 --max-tokens 8 --threads 4 --kv-cache f16 --max-context 128 --prefill-batch-size 64` with each GGUF and `--compute cpu`, `--compute auto` or `--compute vulkan`. Run the oracle with the same prompt, `--kv f16 --activation weight-only --reference-execution full-prefix --steps 8 --threads 4` and the corresponding `--precision q4_k`, `q5_k` or `q6_k`. The HTTP checks use `/v1/chat/completions` in batch and SSE modes, `/v1/jev/score` and `/v1/jev/grouped` with `mode=block_choice`.

For the native Q4_K F32-KV retest, use `--kv-cache f32` in the CLI or server and `--kv f32` in the oracle. The historical RADV Q4_K replay preceded resident F32 KV support. The Q4_K audio fixture also passes CPU and Auto with F32 KV. Auto runs its audio projections on Vulkan and its Thinker decoder on CPU. [Native results](validation.md#2026-12-02-native-q4_k-f32-kv)

For the M3 Max resident Vulkan F32-KV replay, use `--kv-cache f32 --compute vulkan` and `--kv f32 --activation weight-only` in the oracle. Capture `prompt_ids,qwen3.resident_logits,generated_ids`. [Device replay](validation.md#2026-12-03-resident-vulkan-with-f32-kv)

The sequential local replay uses the same F32-KV fixture for newly exported weights. Its receipts retain the export hash and separate CLI, HTTP batch and SSE checks after each temporary GGUF is removed. [Sequential validation](validation.md#2026-12-04-sequential-local-weight-validation)

The Q8_0 Thinker passes the same F32-KV independent CPU check on M3 Max. Use `--precision q8_0`, `--activation weight-only` and `--reference-execution full-prefix`. Capture `prompt_ids,result_output,generated_ids` with `RMI_PARITY_FILTER`. [Q8_0 verification](validation.md#2026-12-02-m3-max-q8_0-thinker-with-f32-kv)

To measure source FP8 activation rounding, use Transformers 4.57.6 and keep the Q8_0 oracle's `result.json` and `logits-*.f32` sidecars for `你好，请简短介绍自己。`. The source replay verifies the ModelScope weights and applies the pinned vLLM dynamic per-token E4M3FN round trip to the 448 compressed decoder linears in the F32 CPU reference.

```sh
.venv/bin/python -m tools.oracle.sophon_realtime.source_fp8_oracle \
  --model-dir models/Sophon-Realtime-32B-Tag \
  --gguf-reference target/sophon/q8-f32kv-oracle/result.json \
  --output target/sophon/source-fp8
```

Pass `--reference-execution cached` for a prompt forward followed by single-token forwards. To compare a prototype trace, also pass `--rust-trace` with `prompt_ids,result_output,generated_ids` captured and match the KV type. If a trace ends early, set `--steps` to the number of prediction rows to compare. The comparison stops at the first differing generated history, writes its report, and exits with an error on a numerical or greedy mismatch. [Prototype results](validation.md#2026-12-03-source-fp8-prototype)

For the M3 Max Q4_0 image-and-audio fixture, use the F32 vision projector, the matching Q4_0 audio projector and F32 KV. CPU and Auto each pass the independent vision, audio and Thinker comparisons. [Mixed-input results](validation.md#2026-12-02-q4_0-image-and-audio-with-f32-kv)

For the single-image fixture, pass the same Rust trace to the vision and Thinker oracles. The vision oracle selects the 32 ordered vision checkpoints from the trace. Pass its `result.json` as `--vision-result` to the Thinker oracle with `--reference-execution full-prefix --prompt 'Describe this image in one short sentence.'`. The Thinker comparison checks the hashes of the projected image and every DeepStack plane, renders the multimodal prompt with the official tokenizer, and obtains the three rotary axes from Transformers.

For a single 16 kHz mono PCM16 clip, capture the Rust audio chat with `RMI_PARITY_FILTER=prompt_ids,result_output,generated_ids,sophon.audio.mel,sophon.audio.encoder,sophon.audio.projected`. Run `python -m tools.oracle.sophon_realtime.audio_oracle --activation f32 --wav <clip> --rust-trace <trace>` against the audio GGUF. Pass its `result.json` as `--audio-result` to the Thinker oracle with the same trace and prompt, `--activation weight-only` and `--reference-execution full-prefix`. Match `--kv` and `--precision` to the Rust run. Set `--steps` to the number of prediction rows, including a stop prediction when present in the trace. The reference checks the projection and trace hashes and uses linear text positions for audio. [Q4_0 replay](validation.md#2026-12-01-same-gguf-q4_0-audio-to-thinker-reference)

The matching Q8_0 audio and Thinker replay uses `--precision q8_0` and `--kv f32` with the same procedure. The 7,587-sample clip produces three prediction rows including EOS. [Q8_0 audio replay](validation.md#2026-12-02-m3-max-q8_0-audio-with-f32-kv)

For an image and a clip in one prompt, supply both `--vision-result` and `--audio-result`. Capture the 32 vision checkpoints and pass those trace records to the vision oracle. Pass the full trace to the audio and Thinker oracles. The combined reference applies M-RoPE and DeepStack at the image slots and advances audio along text positions.

To capture predictions from the resident Vulkan Thinker, select `qwen3.resident_logits` explicitly in `RMI_PARITY_FILTER` with `prompt_ids,generated_ids` and any needed media checkpoints. This records one raw logit row at the end of prefill and one after each decode, including the prediction that stops on EOS. Use `result_output` for the CPU token-major trace. Pass the trace and the two media oracle results to the Thinker oracle with `--steps` set to the number of prediction rows.

For the F32-KV image entrypoint comparison, trace the CLI with `--image red.png --compute cpu --kv-cache f32 --max-context 256 --prefill-batch-size 64 --max-tokens 3 --temperature 0 --threads 4`. Use the same prompt and pass `--kv f32 --activation weight-only --precision q4_0 --steps 3 --threads 4` to the oracle. [CLI and HTTP results](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/entrypoint-results.json)

## Independent F32 vision oracle

The converter now writes the generic boolean `clip.vision.preserve_f32=true`, so the shared encoder's existing lossless path retains F32 linear weights and activations. The historical `mmproj-F32.gguf` stored F32 but used Q8-prepacked weights and dynamic Q8 inputs for aligned linears, with F32 fallback for the 4304-wide FFN-down input. Its CLI/HTTP image passes remain historical functional evidence. Missing/false metadata retains that default path; the existing WeVisOne behavior is preserved.

[vision-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/vision-results.json) records the separately named `vision-lossless-mmproj-F32.gguf` (`38c73644…`). Its 352 tensor payloads and all original metadata match the historical asset (`75a9be7a…`); the only added metadata is the opt-in. The official Transformers **4.57.6 `Qwen3VLVisionModel`**, without a thinker or custom scalar forward, passes **32/32** checkpoints with the same exported F32 weights on CPU with four threads. The fixed 32×32 red image resizes to 256×256: 64 rows of width 5120, from the 1152-wide, 27-layer tower and DeepStack layers 8/16/24. The unchanged gates are rRMSE <= 0.001 and cosine >= 0.999999; worst rRMSE is 1.26997018e-5 and minimum cosine is 0.9999999999195905, with no divergence.

For the retained remote Rust capture, rerun the official reference into a fresh directory:

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
PYTHONPATH=/opt/venv/lib/python3.12/site-packages .venv/bin/python \
  -m tools.oracle.sophon_realtime.vision_oracle \
  --model-dir models/Sophon-Realtime-32B-Tag \
  --gguf models/Sophon-Realtime-32B-Tag-GGUF/vision-lossless-mmproj-F32.gguf \
  --image target/sophon/entrypoints-final-reviewed-q8-cpu-vision-33367/red.png \
  --rust-trace target/sophon/vision-lossless-33367/vision-lossless-rust.jsonl \
  --rust-binary target/sophon/vision-lossless-33367/vision-lossless-lib-test \
  --source-manifest target/sophon/vision-lossless-33367/vision-lossless-source-manifest.json \
  --output target/sophon/vision-reference-fresh
```

The report's `reproduction` section records the existing ignored Rust image fixture and its 32 exact trace names. Pass those exact names to `RMI_PARITY_FILTER`. The historical shared-default asset produces the same projected and DeepStack plane hashes before and after the opt-in change. Lossless CPU CLI/HTTP image chat and single/grouped JEV pass all nine checks with Q8_0 Thinker and F16 KV. Strict Vulkan passes all 32 vision checkpoints. CLI and HTTP probabilities agree in the strict Vulkan single, block-choice and two-group multi-select replays. [Still-image results](validation.md#2026-12-03-q8_0-still-image-alignment-and-http-usage)

For video, capture the CPU CLI with `--video` and the same 32 vision checkpoints per temporal patch. Include `sophon.video.frame_indices,sophon.video.positions,prompt_ids,result_output,generated_ids` in the trace filter. Run `vision_oracle` with `--video` in place of `--image` to compare the sampled frame indices, patch grid, projected rows and DeepStack against the pinned Qwen3-VL video processor and vision model. Pass its result via `oracle --vision-result` with the original CLI prompt. The Thinker oracle also compares every prompt ID and rotary axis.

## Audio, speech and integration evidence

Audio grouped scoring uses `/v1/jev/audio_grouped` with raw base64 `audio`, `context`, `questions:[{text,groups:[{label,options}]}]` and optional `mode` (`multi_select` by default or `block_choice`). It shares bounded decoding, resident scoring and per-group normalization with the CLI. Nonfinite `description:value` scores are rejected before inference in both entrypoints; the existing single-mode `/v1/jev/audio` protocol is retained. Measured combinations and artifact identities remain separate from this schema.

Replacement host 31344 passes real CPU single, block-choice and default multi-select CLI/HTTP checks with **zero probability differences** and seven HTTP 400 cases. The distinct CLI/server (`e842da75…` / `88206ac9…`) use Q6_K thinker + F32 audio and a 250ms synthetic tone; this establishes protocol consistency, not speech quality or a matching-format/GPU numerical pass. Server tests pass 112/112; the same-feature CPU-only full suite retains the baseline's identical 16 failures (1566 to 1568 passes, 106 ignored). The original harness health-response parse failure remains recorded. See the artifact-bound [entrypoint](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/entrypoint-results.json) and [regression](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/shared-regression-results.json) reports.

- The audio results include fourteen F32/BF16 boundary cases, historical runtime-QDQ failures, and 27 later short comparisons across nine formats and three policies with F32 activations. [Audio results](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/audio-results.json)
- Matching Q4_K Thinker and audio GGUFs pass short native RADV CLI, HTTP batch/SSE, and single/grouped JEV on CPU, Auto and strict Vulkan. All six same-GGUF Thinker logits and greedy checks pass. The CPU-to-device JEV probability differences remain above the historical `1e-7` comparison. [Native RADV results](validation.md#2026-12-02-matching-q4_k-audio-and-thinker-on-native-radv)
- [talker.md](talker.md) and [precision-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/precision-results.json): exact tokenizer/schedule checks, 29 independent precision jobs, export/runtime separation and extended F32 fixtures.
- The Q4_1 short speech retest passes 19/19 Talker logit and greedy comparisons per policy on M3 Max, plus CLI and HTTP WAV/PCM/SSE. The connected F32 waveform rRMSE is `4.17585e-4` against `0.01` on both device policies. [Q4_1 retest](validation.md#2026-12-01-q4_1-talker-and-connected-waveform-retest)
- Reproduce the packed Flow projection regression with the Vulkan test below. For current same-GGUF Talker comparisons, use `talker_oracle --activation f32`. [Speech verification](validation.md#2026-12-01-packed-vulkan-flow-projections)
- On RADV, the corrected Flow shader passes the short F32 and Q8_0 speech waveform gates on CLI and HTTP WAV, PCM and SSE. Both formats pass 19 independent Talker logit and greedy checks on each compute policy. [RADV verification](validation.md#2026-12-01-corrected-radv-speech-on-port-35709)
- With F16 KV, Q8_0 and all three K formats pass the independent short text comparison, CLI, HTTP batch and SSE, and single and grouped JEV on CPU, Auto and strict Vulkan on RADV. The Q5_K strict grouped CLI passes two isolated replays after initial device loss. [RADV Thinker verification](validation.md#2026-12-01-radv-packed-thinker-submissions)
- Native RADV port 36206 passes the F32 and Q8_0 short speech and Talker checks, Q4_1 F16-KV text and JEV on all three policies, and strict Vulkan Q4_0 image entrypoints. [36206 runtime verification](validation.md#2026-12-01-native-radv-verification-on-port-36206)
- Native RADV Q4_0 and Q8_0 audio with matching Thinker and F16 KV pass the two-row independent logits checks and CLI/HTTP batch/SSE and audio JEV entrypoints on all three policies. The updated Q8_0 audio file retains one BF16 matrix and passes its sampled tensor budget. [Audio verification](validation.md#2026-12-01-radv-audio-understanding-with-matching-thinker-weights)
- Native RADV port 34552 passes timed video and mixed media on CLI and HTTP, including SSE and both video JEV modes. It also passes short F32 speech on CPU, Auto and strict Vulkan. The native-to-M3 waveform comparison remains above the cross-architecture gate. [34552 verification](validation.md#2026-12-01-native-video-and-speech-verification-on-port-34552)
- F16 and BF16 short speech also pass all three policies on port 34552, including CLI WAV, HTTP WAV/PCM/SSE and 114 independent Talker logit and greedy checks. [Float speech validation](validation.md#2026-12-02-native-f16-and-bf16-speech)
- [flow-activation-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/flow-activation-results.json): nine formats across CPU, Auto and strict Vulkan for short Flow/HiFT component comparisons.
- [thinker-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/thinker-results.json): eight-step thinker metrics and subsequent format results.
- [entrypoint-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/entrypoint-results.json): artifact-bound text/image/JEV, Q4_0 serial speech CLI/HTTP on CPU/Auto/Vulkan, mixed-format audio, F32 TTS and strict device failures.
- [performance.json](performance.json): same-host validation timings and paging/profile limitations.

The audio, talker and code2wav references use pinned official component code with independent GGUF decoders. All floating-point/quantized comparisons use declared numerical gates; exact checks are reserved for discrete contracts. Commands and component contracts are in [the converter guide](../../converter/sophon_realtime/README.md). CLI and HTTP compose the same model-local encoder/talker/flow/HiFT implementations.

The Code2Wav oracle defaults to the released F64 HiFT pitch predictor and its cast back to the F32 mel dtype. Use `--hift-f0-precision f32` to replay archived comparisons made with the former F32 predictor. Both modes use the same intermediate and waveform gates. [Extended fixture results](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/precision-results.json)

Run the real-weight streaming regression with `RMI_SOPHON_HIFT=/path/to/hift-F32.gguf` and `RMI_SOPHON_COMPUTE=cpu`, `auto` or `vulkan`.

```sh
cargo test --locked --profile release-fast --features vulkan,parity-trace --lib \
  models::sophon_realtime::hift::tests::real_hift_stream_bounds_history_and_matches_prefix_replay \
  -- --ignored --exact --nocapture
```

The fixture feeds 104 mel frames in five calls and compares each emitted chunk against the full-prefix waveform with a 0.01 rRMSE bound. The HTTP replay checks the same chunk boundaries and samples after a 96-token speech request. [Streaming results](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/streaming-results.json)

For a connected Code2Wav replay, supply `--input` with the usual prompt, tokens and noise fields and omit `mel` and `mel_frames`. HiFT then uses the reference's Flow output. The excitation still covers 480 samples by nine values per F0 frame. Supplying an explicit mel keeps the independent HiFT fixture mode. [Cross-architecture reference](validation.md#2026-12-02-connected-cross-architecture-reference)

```sh
PYTHONPATH=/opt/venv/lib/python3.12/site-packages .venv/bin/python -m unittest \
  tools.oracle.sophon_realtime.test_oracle \
  tools.oracle.sophon_realtime.test_vision_oracle \
  tools.oracle.sophon_realtime.test_audio_oracle \
  tools.oracle.sophon_realtime.test_talker_oracle \
  tools.oracle.sophon_realtime.test_code2wav_oracle
```

Use new output directories for every real comparison. Keep checkpoint binaries, models and generated audio on the inference host; only small JSON reports and logs belong in the review checkout.


## Mixed Vulkan follow-up (2026-11-19)

Audio projections, block attention and frontend; Talker projection offload; Flow projections/convolutions/attention; and HiFT convolutions/STFT/iSTFT now execute on Vulkan. Host layout, normalization, pointwise operations and sampling remain explicit; Talker also retains biased Qwen2 attention/RoPE/F32 KV and its output head on CPU. Strict mode propagates device errors. Auto discards a failed operation, recomputes it on CPU and disables that component's device for the session.

All 81 format/component/backend combinations execute. F32/F16/BF16 pass all 27 short component gates. These fixtures run Flow and HiFT independently, with a supplied HiFT mel. On November 19, the connected F32/F16 nonstream speech fixtures failed the unchanged CPU/device waveform gate. BF16 nonstream and all three streaming comparisons passed. Same-input real HiFT replay and official-reference replay isolate the nonlinear amplification of the small Flow mel differences. The November 20 M3 Max repair passed all three nonstream waveform gates. Block-quantized failures, including greedy divergence, remain recorded. See [vulkan-results.json](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/vulkan-results.json), [coverage.json](coverage.json), and [validation.md](validation.md).

The new mixed Q4_0 thinker/F32 audio/F16-KV CPU/Auto fixture also covers audio CLI, HTTP batch/SSE and single JEV. Same-backend CLI/HTTP probability differences are zero; CPU/Auto probabilities differ by `0.00033009495` and fail the `1e-7` comparison. The final real Auto JEV CLI retest confirms pure JSON stdout after moving runtime contract diagnostics to stderr, with unchanged probabilities. Original invalid stdout remains a failed RED record; these interface probes do not establish backend numerical acceptance or speech quality.

Reproduce device tests with the existing library test target (no new executable):

```sh
cargo test --locked --profile release-fast --features vulkan,parity-trace \
  --lib models::sophon_realtime -- --include-ignored --skip real_
cargo test --locked --profile release-fast --features vulkan \
  --lib packed_flow_projection_retains_the_rounding_residual -- --ignored
RUST_GPU_MIN_OUTPUTS=0 cargo test --locked --profile release-fast \
  --features vulkan,parity-trace --lib \
  projection_session_preserves_qkv_bias_and_f32_kv_across_decode -- --ignored
```

For real components, set `RMI_SOPHON_COMPUTE=cpu|auto|vulkan` and the existing `RMI_SOPHON_AUDIO`, `RMI_SOPHON_TALKER`, `RMI_SOPHON_FLOW`, `RMI_SOPHON_HIFT`, `RMI_SOPHON_WAV` and `RMI_SOPHON_CODE2WAV_INPUT` paths; run `real_audio_checkpoints`, `real_talker_checkpoints` or `real_code2wav_checkpoints` with `parity-trace`, then use their matching precision Oracle commands above. Use `--activation f32` for F16 and block-quantized Flow. A full CPU speech trace filtered to `sophon.flow.mel,sophon.hift.source,sophon.hift.spectrum,sophon.hift.waveform` can be replayed by `real_hift_device_replays_identical_inputs` using `RMI_SOPHON_HIFT_TRACE` and `RMI_SOPHON_HIFT`.

## Realtime voice replay

Start the server with the Thinker, audio projector, Talker, Code2Wav and pinned Silero exports. Use an existing mono 16 kHz PCM16 speech fixture and the `websocket-client` package from the validation environment. [Server command](../../../docs/develop/SOPHON_REALTIME.md#实时语音-websocket)

```sh
.venv/bin/python -m tools.oracle.sophon_realtime.realtime_ws_replay \
  --url ws://127.0.0.1:8080/v1/realtime --scenario all --wav input.wav
```

The client checks the session and item IDs, manual commit, VAD boundaries, turn decisions, 24 kHz PCM16 delivery, playback acknowledgement, stale controls, barge-in with a second reply, and a new connection. Add `--pcm-output` to save manual-mode PCM on the inference host for tolerance-based comparisons. [Validation details](validation.md)

The camera append regression submits an empty entry followed by red and blue frames, then checks the image on the committed turn. [Camera protocol and regression](validation.md#2026-12-02-stacked-realtime-camera-frames)

Run `cargo test --locked --lib app::server::realtime::tests::premature_reply` to check resumed speech after a queued or active automatic reply. The tests verify sample order and cancellation, including the playback item used by a backchannel continuation. [Merge window regression](validation.md#2026-12-02-speech-resumption-after-an-automatic-reply)

The resume scenario reconnects before committing buffered input and again during a spoken response. It compares the replayed event payloads, checks that the original reply completes, and verifies playback acknowledgement, token rotation, socket replacement, cursor errors and lease expiry.

```sh
.venv/bin/python -m tools.oracle.sophon_realtime.realtime_ws_replay \
  --url ws://127.0.0.1:8080/v1/realtime --scenario resume --wav input.wav \
  --max-output-tokens 3 --instructions '只回答：好。' --timeout 420
```

For speculative replies, set `RUST_LOG=info,rust_model_inference::app::server::realtime=debug` when starting the server and redirect its output to `server.log`. Use the short Mandarin audio fixture from the voice replay. The client waits for private PCM before sending the remaining silence needed for approval. The discard scenario resumes speech during the draft and checks that the cancelled worker sends no reply events.

```sh
for scenario in speculative speculative_discard; do
  .venv/bin/python -m tools.oracle.sophon_realtime.realtime_ws_replay \
    --url ws://127.0.0.1:8080/v1/realtime --scenario "$scenario" --wav input.wav \
    --max-output-tokens 3 --instructions '只回答：好。' --turn-fallback-s 2 \
    --speculative-log server.log --timeout 420
done
```

For the comparison run, start the server with `SOPHON_SPEC_AT=0` and run `--scenario speculative` without `--speculative-log`. Add `--pcm-output` to both runs to compare the retained PCM.

The `backchannel_resume` scenario disconnects during the linked reply, resumes from the event immediately before its first PCM delta, and sends a third turn after playback acknowledgement. Start the server with `SOPHON_SPEC_AT=0` and use a short Mandarin interjection such as `嗯，对` for the second clip.

```sh
.venv/bin/python -m tools.oracle.sophon_realtime.realtime_ws_replay \
  --url ws://127.0.0.1:8080/v1/realtime --scenario backchannel_resume \
  --wav input.wav --barge-wav backchannel.wav --max-output-tokens 12 \
  --instructions '请用中文介绍早晨锻炼的好处，直接说一句完整的话。' \
  --turn-fallback-s 2 --tail-silence-ms 2600 --timeout 840
```

For the backchannel replay, commit the same speech clip with server VAD enabled and `auto_response: false`. Request 12 output tokens with the instruction `请用中文介绍早晨锻炼的好处，直接说一句完整的话。`. Acknowledge either the first 120 ms or the first 520 ms of PCM. Enable automatic response, set `max_output_tokens: 5`, and append the short 16 kHz Mandarin interjection and silence. The 120 ms case uses `嗯嗯` and 2.6 s of silence. The 520 ms case uses `嗯，对` and 0.8 s of silence. Check the cancelled transcript, the new reply's `continued_response_id`, the continuation PCM and terminal event, then acknowledge the original item again. The receipts pin both synthesized clips and record the real model's turn probabilities. [Realtime receipts](https://github.com/gouzil/rust-model-inference/blob/1b5e1cb6b1f185e888f20aa61ee245ce568e5510/tools/oracle/sophon_realtime/realtime-results.json)
