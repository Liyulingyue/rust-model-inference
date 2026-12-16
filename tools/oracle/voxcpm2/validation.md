# VoxCPM2 validation

2026-12-16, Mac mini M4 (arm64, 16 GiB), macOS 27.2.1, MoltenVK, Rust 1.100.1, Python 3.12.16, Torch 2.15.0. Rust used the repository's `release-fast` profile with LTO off, debug info disabled and the native CPU target. All speech runs used four threads, one utterance, seed 123, CFG 2, F32 activations and F32 KV.

## Contract

[ModelScope inventory](sources.json) at `8d81fcb3ba8f2aeb5a6ea5c219e9eb9d171e0bac` and [OpenBMB/VoxCPM](https://github.com/OpenBMB/VoxCPM/tree/300e4260b509066151d623dc9c0aa922cf82232b) at `300e4260b509066151d623dc9c0aa922cf82232b` were pinned independently. [Commands and dependencies](README.md) · [Conversion contract](../../converter/voxcpm2/README.md) · [GGUF inventories and SHA-256](exports.json).

- All six input file hashes match the pinned ModelScope inventory. The independent directory audit found all 810 tensors in each file with the expected names, shapes, types and metadata. The original 577 BF16 network tensors were checked against both BF16 and F32 exports. No values changed. F16 changed 204,251 values when rounding the 420 projection matrices. The six block exports each store exactly 420 projections in their declared format. IQ and Q2_K/Q3_K have no matching encoder in the repository's block exporter.
- The 28-layer base LM uses 16 query heads, 2 KV heads, 128 channels per head and LongRoPE. The 8-layer residual LM has no RoPE. Both have width 2,048. The 12-layer local encoder and 12-layer flow model have width 1,024. The audio branch uses 512-dimensional finite scalar quantization with scale 9. The 16 kHz encoder produces four 64-channel frames per 2,560 samples. The 48 kHz decoder emits 1,920 samples per frame.
- [Exact tokenizer fixtures](tokens.json) are the IDs from the upstream wrapper, with no automatic BOS. They cover Han splitting, Unicode whitespace, combining marks, emoji and special token spellings. Numeric 103/104 delimit reference audio. The configured prompt aliases have IDs 73448/73449 beyond the embedding table and are rejected at the request boundary.
- `fixtures.py` generates independent 3,591- and 2,157-sample PCM16 clips at 16 kHz. Reference audio is right-padded and continuation audio is left-padded. The combined case checks the exact masked prefix `[103,-1,-1,104,59320,60150,59419,59495,65,59320,59496,59495,59320,59792,59868,67,59320,101,-1]` with `-1` representing acoustic positions.

## Acceptance rules

The short requests use three flow steps and a two-patch cap (15,360 samples). They exercise prefill, autoregressive advance and causal decoding. `plain` uses Chinese text, `reference` uses a text file plus an instruction and isolated reference, `continuation` uses stdin plus audio and a transcript, and `combined` uses both audio modes. The longer `natural` case uses `你好。` with ten flow steps and a cap of 28, allowing the learned stop to fire. Both the official and native buffered calls retain continuation history. Streaming is compared to the upstream streaming decoder with a fresh state.

Exact checks cover the prefix, individual stop decisions, dimensions, finite non-silent output, 48 kHz mono PCM16 sample counts, HTTP status and media type. Floating point comparisons use the following limits selected before the matrix run. Relative RMSE is the L2 norm of the error divided by the reference norm.

| Quantity | Limit |
| --- | --- |
| Initial F32 noise | maximum absolute error ≤ 2e-5 |
| Generated latents | relative RMSE ≤ 0.01 |
| Stop logits | maximum absolute error ≤ 0.05 and identical argmax |
| Float waveform and each serialized output | relative RMSE ≤ 0.1 and cosine ≥ 0.99 |
| Auto and Vulkan output vs native CPU in the same mode | relative RMSE ≤ 0.1 and cosine ≥ 0.99 |

These limits allow for F32 reduction order, flow integration, nonlinear codec amplification and PCM16 rounding. For PCM the official signal is clipped to the representable range. The supplementary spectrum metric is the cosine of `log1p(100 * abs(STFT))` with a Hann window of 1,024 samples and a hop of 240. Waveform deviation across different weights measures sensitivity to the export. It does not establish perceived quality, intelligibility or speaker similarity.

## Scope and review

The model and its codec, network and tokenizer live under `src/models/voxcpm2`. Only the module registration, CLI dispatch and TTS orchestration, server backend and speech route changed outside that directory in Rust production code. The same speech request preparation, sampling, inference and decoder serve both entry points. The server validates per-request options before generation and reserves one slot for the duration of the worker. The streaming response waits for the first successful patch.

No shared operator, existing model, Cargo dependency, executable or default policy changed. The [default audit](../../../scripts/default_audit.py) now records all seven cache and sampling defaults. The [review notes](../../../docs/develop/COMPLETED_NOTES.md) explain their initial values. An empty speech request is invalid and has no default. The existing Dots resampler and Qwen3 Snake implementation are reused without modification. Cargo metadata lists the same nine binary names and paths as the baseline. No chat template or JEV applies to this speech-only model.

## Same-weight comparisons

All 108 rows passed, covering four requests, nine storage types and three backends. Each row contains a CLI WAV and two real HTTP responses (WAV and incremental PCM), for 324 outputs. The [per-request matrix](matrix.tsv) includes errors, timings, actual CPU and Vulkan projection counts and cumulative submission counters. The latter reset per process. Times in this correctness sweep include host contention and tracing. See the separate natural-stop measurements below for timing scope.

The first six numeric columns are worst relative RMSE across all requests and backends, using the same weights. “vs CPU” compares all serialized modes to the native CPU. The last two columns measure the effect of changing weights **within the official model**. They show maximum waveform relative RMSE and minimum spectral cosine vs the original BF16 model. Large changes in the block formats make BF16 the preferred choice for source fidelity.

| Storage | Latents | Float wave | CLI WAV | HTTP WAV | HTTP stream | vs CPU | Export drift | Export spectral cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 1.3218e-05 | 4.1411e-05 | 0.00038649 | 0.00038649 | 0.00038648 | 0.0001086 | 0 | 1 |
| F32 | 1.3883e-05 | 4.7442e-05 | 0.0003885 | 0.0003885 | 0.0003885 | 0.00011654 | 0 | 1 |
| F16 | 1.2007e-05 | 3.9379e-05 | 0.00038682 | 0.00038682 | 0.00038681 | 5.1042e-05 | 1.1659e-05 | 1 |
| Q8_0 | 0.0017245 | 0.0027793 | 0.0027702 | 0.0027702 | 0.0027494 | 5.4356e-05 | 0.1146 | 0.99918 |
| Q4_0 | 1.4056e-05 | 2.7343e-05 | 0.00049649 | 0.00049649 | 0.00049648 | 5.8747e-05 | 0.88417 | 0.94827 |
| Q4_1 | 1.5291e-05 | 4.0384e-05 | 0.00058987 | 0.00058987 | 0.00058986 | 6.8731e-05 | 0.82125 | 0.97384 |
| Q4_K | 7.1683e-06 | 1.8245e-05 | 0.00058766 | 0.00058766 | 0.00058766 | 5.7862e-05 | 0.77336 | 0.92361 |
| Q5_K | 1.0785e-05 | 2.4111e-05 | 0.00039782 | 0.00039782 | 0.00039782 | 5.5787e-05 | 0.50336 | 0.98948 |
| Q6_K | 6.8419e-06 | 1.798e-05 | 0.00041379 | 0.00041379 | 0.00041379 | 5.0123e-05 | 0.79212 | 0.98077 |

The worst same-weight PCM relative RMSE was 0.0027703 and the minimum PCM cosine was 0.99999618. Stop logits differed by at most 0.008780, with identical decisions. The observed noise difference was zero. Every case had matching prefix IDs and sample count. On the combined BF16 fixture, CPU executed 614 projection groups. Auto used 241 CPU and 373 Vulkan groups. Strict Vulkan used 614 Vulkan groups with 615 submissions including initialization. Every Auto and Vulkan row recorded nonzero device activity for each interface.

### Locating the Q8_0 continuation difference

The prefix and random draws agree. The first visible difference is already in the semantic state supplied to diffusion after prefill. Let `d` be `native["semantic"][0] - official["semantic"][0]` and `W` be the original 2,048 × 512 `fsq_layer.out_proj.weight` matrix widened from BF16. A single finite scalar quantization step moves the result by one column of `W` divided by 9. Searching both signs and all columns gives the same minimum for CPU, Auto and Vulkan. The maximum absolute entry of `d + W[:, 90] / 9` is at most 5.20e-6 (zero-based column 90). The next-best residual exceeds 0.0139. This is consistent with one rounding boundary crossing. The first step's latent relative RMSE is 0.00138. The original acceptance limits apply unchanged.

### Default-parameter greeting

As an additional stress test, the BF16 CPU CLI and HTTP server received `你好，欢迎使用语音合成。` and seed 123 with no explicit steps, guidance or length. All three independently generated PCM outputs match the upstream text prefix, 16-patch stop sequence and duration (122,880 samples, 2.56 s). Worst waveform relative RMSE is 0.09480, cosine 0.99549 and spectral cosine 0.99823. The float and PCM comparisons pass the audio limits, with little headroom on relative RMSE.

Applying the short-request latent and stop-logit limits to the **free-running** trajectories fails. Latent relative RMSE is 0.08801 vs 0.01 and maximum logit difference is 0.44115 vs 0.05. Initial noise agrees. The first seven patches have latent relative RMSE at most 0.001043. On patch eight, the semantic difference matches a single negative FSQ step in column 149 of the same projection (maximum residual 7.43e-7). Subsequent patches condition on different audio. This result is reported outside the 108-row short-request matrix.

[History replay](history.py) compared every official prediction to Rust at the same audio history. The worst of 16 single-patch latent relative errors was 7.543e-5, with aggregate 2.596e-5 and maximum stop-logit error 1.145e-5. This diagnostic passes the original intermediate limits. It explains the amplification of small numerical differences during generation. It gives no guarantee of trajectory agreement on longer inputs, different voices or other devices.

## Focused checks and regressions

- The 10 official token sequences matched Rust exactly. A modified speaker control is rejected. Six Python converter tests cover source geometry and offsets, tokenizer aliases, type selection, F32 widening and convolution folding.
- An isolated codec check spans five input patches (12,800 samples) and 20 encoder frames. With the same official latents, both decoders produced 38,400 samples. The encoder, buffered decoder and incremental decoder have relative RMSE 1.4132e-6, 2.6042e-7 and 2.6433e-7 respectively. Maximum absolute errors were 1.0729e-5, 2.0862e-7 and 1.9372e-7. Each cosine exceeded 0.99999. The relative RMSE limit was 0.002.
- Before the CLI fix, an invalid `--max-tokens junk` continued to model loading. Both programs now reject it before loading weights. Three CLI integration tests pass. They cover architecture routing, missing assets, unsupported task flags, reference pairing, invalid budgets, device conflicts and unrelated model arguments.
- The first F16 implementation rounded batched F32 inputs to half in the prepared CPU kernel. On the combined case, the F16 CPU latent relative RMSE was 7.859e-4 and the GPU result was 5.053e-6. Selecting the existing weight-only F16 binding reduced CPU error to 4.735e-6 without changing other models. A two-row projection test protects the activation precision.
- `cargo test --locked --profile release-fast --lib` on `387c1bce140272ad8d848f9766122a81d812b6d9` yielded 2,259 passed, 157 ignored, 1 failed. With VoxCPM2 it yielded 2,276 passed, 159 ignored, 1 failed. Both failures were `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise` with identical values 3236000121 and 3236000120 at element 8. That existing assertion and its operator are unchanged. All 17 new regular library tests and both opt-in real-asset tests passed. The optimized Vulkan binaries built and `cargo fmt --all -- --check` passed.

## Natural stop and service behavior

The BF16 natural-stop fixture produced 30,720 samples and decisions `[0, 0, 0, 1]` on all three backends, matching the official reference. The spectral cosine exceeded 0.99999 on each backend. See [performance.json](performance.json) for single-run timings and actual projection counts and [the same-host comparison](../../../docs/develop/VOXCPM2.md) for measurement scope and transfer costs.

| Backend | Latent relative RMSE | Float waveform relative RMSE | Worst PCM relative RMSE across CLI, HTTP WAV, raw and streamed PCM | Maximum stop logit error |
| --- | ---: | ---: | ---: | ---: |
| CPU | 3.275e-6 | 6.228e-6 | 3.161e-4 | 3.815e-6 |
| Auto | 4.334e-6 | 1.1033e-5 | 3.098e-4 | 1.9074e-5 |
| Vulkan | 2.583e-6 | 6.299e-6 | 3.158e-4 | 4.1962e-5 |

With both Vulkan ICD variables set to a missing file, Auto executed 614 CPU and zero GPU projection groups per combined request. The CLI, `--serve` WAV and streaming PCM passed the same-weight comparison (worst PCM relative RMSE 3.547e-4). Strict Vulkan failed at startup with exit codes 1 (CLI) and 2 (server). The loopback check also verified model discovery, an unavailable chat route (404), concurrent speech rejection (429), cancellation after the first patch and a subsequent successful request. The slot was available again after 0.21 seconds in that run. Negative cases cover invalid text, seed, sampling bounds, model ID, format, unsupported fields, malformed conditioning, incomplete pairs and tokenizer-only aliases (400).
