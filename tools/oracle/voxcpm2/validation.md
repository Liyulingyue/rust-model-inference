# VoxCPM2 validation

2026-12-16, Mac mini M4 (arm64, 16 GiB), macOS 27.2.1, MoltenVK, Rust 1.100.1, Python 3.12.16, Torch 2.15.0. Rust used the repository's `release-fast` profile with LTO off, debug info disabled and the native CPU target. All speech runs used four threads, one utterance, seed 123 (321 for `journey`), CFG 2, F32 activations and F32 KV. The F16 rows of the per-request matrix were re-measured on 2026-12-26 on x86-64 (Intel Core Ultra 5 125H, Vulkan on the Intel iGPU) after the F16 path started to honour the ordered reduction; see [Same-weight comparisons](#same-weight-comparisons).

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

The model and its codec, network and tokenizer live under `src/models/voxcpm2`. CLI and HTTP share request preparation, sampling, inference and decoding. The server decodes conditioning WAVs and validates requests before acquiring the generation slot. It holds that slot for the lifetime of the generation worker. Buffered responses report the effective seed in `x-audio-seed`. Streaming waits for a successful first patch.

The follow-up to `31c7fb5` adds an opt-in input-order FMA reduction for batched BF16 and F16, a split-half RoPE mode with separate products and an opt-in transposed BF16 single-vector Vulkan kernel. Default BF16, rounded-input, F16×F16 and scalar contracts remain in place; only a model that asks for the ordered reduction gets it. The F16 path keeps its F32 activations and widens the stored weight, so the F16 export no longer rounds the activation to F16 once per token. The tiled upload helper shared with the PaddleOCR-VL and Unlimited-OCR vision paths uses the same byte permutation as the existing resident dense path, writing directly to the mapped upload buffer. No dependency, executable or default backend policy changed. The PaddleOCR-VL and Unlimited-OCR callers use the same transposed byte layout. The packing test covers unaligned BF16 and F32 storage, and a second test asserts that the resident upload and the staged uploads produce the same bytes for the same matrix. Their full model runs were not repeated with the shared upload change.

Each transformer stack runs RMS normalization, QKV projections, attention, residual additions and gated feed-forward layers in one command buffer per stack call. The two causal stacks have separate F32 KV ranges. A request owns the arena until generation ends. Only its successfully written prefix is visible. Encoder patches and guidance branches each have a separate attention domain. Smaller devices that cannot build the graph still have the host-driven projection path. The test runner can require resident execution explicitly.

The [default audit](../../../scripts/default_audit.py) now records all seven cache and sampling defaults. The [review notes](../../../docs/develop/COMPLETED_NOTES.md) explain their initial values. An empty speech request is invalid and has no default. The existing Dots resampler and Qwen3 Snake implementation are reused without modification. Cargo metadata lists the same nine binary names and paths as the baseline. No chat template or JEV applies to this speech-only model.

## Same-weight comparisons

All 108 rows passed, covering four requests, nine storage types and three backends. Each row contains a CLI WAV and two real HTTP responses (WAV and incremental PCM), for 324 outputs. The [per-request matrix](matrix.tsv) includes errors, timings, actual CPU projection groups and Vulkan stack or head calls and cumulative submission counters. The latter reset per process. Times in this correctness sweep include host contention and tracing. See the separate natural-stop measurements below for timing scope.

The first six numeric columns are worst relative RMSE across all requests and backends, using the same weights. “vs CPU” compares all serialized modes to the native CPU. The last two columns measure the effect of changing weights **within the official model**. They show maximum waveform relative RMSE and minimum spectral cosine vs the original BF16 model. Large changes in the block formats make BF16 the preferred choice for source fidelity.

| Storage | Latents | Float wave | CLI WAV | HTTP WAV | HTTP stream | vs CPU | Export drift | Export spectral cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 8.4522e-06 | 2.4623e-05 | 0.00038037 | 0.00038037 | 0.00038037 | 7.3502e-05 | 0 | 1 |
| F32 | 1.2376e-05 | 3.8559e-05 | 0.00038506 | 0.00038506 | 0.00038506 | 7.4523e-05 | 0 | 1 |
| F16 | 5.199e-06 | 1.634e-05 | 0.0003756 | 0.0003756 | 0.0003755 | 4.444e-05 | 4.786e-06 | 1 |
| Q8_0 | 0.0017246 | 0.0027796 | 0.0027701 | 0.0027701 | 0.0027494 | 4.516e-05 | 0.1146 | 0.99918 |
| Q4_0 | 1.3511e-05 | 2.5752e-05 | 0.00049526 | 0.00049526 | 0.00049525 | 4.0976e-05 | 0.88417 | 0.94827 |
| Q4_1 | 1.3852e-05 | 3.6412e-05 | 0.00058757 | 0.00058757 | 0.00058756 | 4.6858e-05 | 0.82125 | 0.97384 |
| Q4_K | 6.463e-06 | 1.6449e-05 | 0.00058553 | 0.00058553 | 0.00058553 | 5.6669e-05 | 0.77336 | 0.92361 |
| Q5_K | 1.0045e-05 | 2.2815e-05 | 0.00039789 | 0.00039789 | 0.00039789 | 4.6708e-05 | 0.50336 | 0.98948 |
| Q6_K | 6.8904e-06 | 1.991e-05 | 0.00041341 | 0.00041341 | 0.00041341 | 3.8391e-05 | 0.79212 | 0.98077 |

The largest same-weight PCM relative RMSE was 0.0027702 and the smallest PCM cosine was 0.99999618. Maximum stop logit error was 0.008780. All prefix IDs, stop decisions and sample counts matched. The observed initial noise difference was at most 2.38419e-07, against a limit of 2e-5. On the combined BF16 request, CPU executed 610 projection groups. Auto and Vulkan each executed 34 heads, two base LM calls, two residual LM calls, two encoder calls and four DiT calls. Each device CLI recorded 45 submissions including initialization, down from 615 for strict Vulkan. Every device row required a resident graph, checked the number of DiT calls and verified no further static weight uploads across HTTP requests.

The F16 rows were re-measured on 2026-12-26 on x86-64 (Intel Core Ultra 5 125H, Vulkan on the Intel iGPU, Torch 2.15.0) after the F16 path started to honour the ordered reduction; the other 96 rows are the 2026-12-16 Apple M4 record. The two hosts agree on the same-weight columns within their own noise floor (about 1e-06), and the reference itself is host dependent at that scale, so the F16 export-drift column is relative to a source reference re-measured on the x86-64 host while the other rows are relative to the M4 source reference. The F16 row improved on every column: the F16 weights now keep F32 activations and the input order instead of the F16×F16 contract, which cut the worst latent error from 1.218e-05 to 5.199e-06 and the worst waveform error from 3.9305e-05 to 1.634e-05.

### Locating the Q8_0 continuation difference

The prefix and random draws agree. The first visible difference is already in the semantic state supplied to diffusion after prefill. Let `d` be `native["semantic"][0] - official["semantic"][0]` and `W` be the original 2,048 × 512 `fsq_layer.out_proj.weight` matrix widened from BF16. A single finite scalar quantization step moves the result by one column of `W` divided by 9. Searching both signs and all columns gives the same minimum for CPU, Auto and Vulkan. The maximum absolute entry of `d + W[:, 90] / 9` is at most 5.20e-6 (zero-based column 90). The next-best residual exceeds 0.0139. This is consistent with one rounding boundary crossing. The first step has a latent relative RMSE of 0.00138. The original acceptance limits apply unchanged.

### Longer speech

The additional BF16 cases use ten Euler steps, guidance 2 and a cap of 4,096 patches. Each patch represents 160 ms at 48 kHz. The greeting uses the actual CLI and HTTP defaults with only the input and seed supplied. The riverside sentence, `清晨，我们沿着河边的小路慢慢走，远处的山和桥都笼罩在薄雾中。`, uses seed 321. The comparison keeps the source prefix, initial noise, stop, length and numeric limits above. The 108-row matrix excludes both stress cases.

The previous PR head `31c7fb5` failed the intermediate limits on `你好，欢迎使用语音合成。` in all three modes. Free-running latent relative RMSE on CPU, Auto and Vulkan was 0.088011, 0.039723 and 0.033877. Maximum stop-logit errors were 0.44115, 0.24261 and 0.20705. On CPU the first discrete difference in the semantic state was one FSQ step at patch eight, column 149. The new CPU path uses input-order FMA for multi-token BF16 projections. The time grid is generated from the closer endpoint and the time embedding uses F32 argument reduction. The grid is especially sensitive to rounding because the phase is scaled by 1,000.

**Independent generation.** The original gates apply to float audio and all four serialized outputs (CLI, HTTP WAV, raw PCM and streamed PCM). The greeting stopped on patch 16 in all three modes, giving 122,880 samples or 2.56 seconds. CPU passed the full comparison. Auto and strict Vulkan passed the audio and decision checks but exceeded the latent and logit limits. On the device the first large semantic change occurred at patch eight, consistent with subtracting FSQ column 319 divided by 9 (maximum residual 2.65e-7).

| Greeting backend | Latent relative RMSE | Maximum logit error | Float waveform relative RMSE | Worst PCM relative RMSE | Minimum PCM cosine | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CPU | 0.00026313 | 1.5259e-5 | 0.00033798 | 0.00042472 | 0.9999999 | Pass |
| Auto | 0.031272 | 0.18530 | 0.043673 | 0.043663 | 0.999048 | Fail |
| Vulkan | 0.031272 | 0.18530 | 0.043673 | 0.043663 | 0.999048 | Fail |

The riverside reference produced 48 patches (368,640 samples, 7.68 s). CPU produced 47 (360,960 samples) and both device modes produced 49 (376,320 samples). All three failed. Each interface produced the same duration as its native CLI. No whole-waveform error is reported for different lengths. The previous CPU also stopped at 47. The maximum CPU patch relative error over the first six predictions fell from 1.5572e-4 to 3.2933e-5. On patch seven the semantic change on CPU and GPU still matches one positive FSQ step in column 243 (maximum residual below 8.5e-7). The initial noise agreed over the common steps.

The improved time grid, reduction order and cached embeddings do not guarantee the same decisions at a hard FSQ threshold. Experiments that changed CPU single-token reduction or batched the time MLP across different grid times made the free-running greeting less accurate. Those changes were dropped.

**Official history supplied to Rust.** For each position the real-weight Rust test starts from the official prefix, reuses the official initial noise and compares Rust's prediction before advancing both LM caches with the official latent. This includes the final position even when a native run stopped earlier. All 128 individual stop decisions agreed, covering both backends on both requests.

| Case | Backend | Official patches | Worst single-patch latent relative RMSE | Maximum stop logit error |
| --- | --- | ---: | ---: | ---: |
| Greeting | CPU | 16 | 2.7133e-5 | 1.5259e-5 |
| Greeting | Vulkan | 16 | 1.3437e-5 | 4.1962e-5 |
| Riverside | CPU | 48 | 1.4481e-5 | 1.1445e-5 |
| Riverside | Vulkan | 48 | 2.6643e-5 | 2.6703e-5 |

**Native history supplied to OpenBMB.** In the reverse direction [history.py](history.py) records the official prediction before replacing each patch for the next step. On the 16-patch greeting the worst single-patch relative RMSE was 1.5490e-5 with CPU history and 4.7901e-5 with Vulkan history. The largest absolute logit differences were 1.5259e-5 and 4.1962e-5. With a native early stop, this diagnostic can only cover the available native history. Both replay directions are separate from the independent results.

[Individual results for equal-length requests](long.tsv) include the four-patch natural stop and the 16-patch greeting. The complete 48-patch test is reproducible via the [longer speech and replay commands](README.md#natural-stop-longer-speech-and-device-availability).

## Focused checks and regressions

- The 10 official token sequences matched Rust exactly. A modified speaker control is rejected. Six Python converter tests cover source geometry and offsets, tokenizer aliases, type selection, F32 widening and convolution folding.
- An isolated codec check spans five input patches (12,800 samples) and 20 encoder frames. With the same official latents, both decoders produced 38,400 samples. The encoder, buffered decoder and incremental decoder have relative RMSE 1.4132e-6, 2.6042e-7 and 2.6433e-7 respectively. Maximum absolute errors were 1.0729e-5, 2.0862e-7 and 1.9372e-7. Each cosine exceeded 0.99999. The relative RMSE limit was 0.002.
- Before the CLI fix, an invalid `--max-tokens junk` continued to model loading. Both programs now reject it before loading weights. Three CLI integration tests pass. They cover architecture routing, missing assets, unsupported task flags, reference pairing, invalid budgets, device conflicts and unrelated model arguments.
- The first F16 implementation rounded batched F32 inputs to half in the prepared CPU kernel. On the combined case, the F16 CPU latent relative RMSE was 7.859e-4 and the GPU result was 5.053e-6. Selecting the existing weight-only F16 binding reduced the CPU error to 4.735e-6 in that experiment. A two-row projection test protects the activation precision.
- The opt-in Vulkan projection tests passed for the BF16 vector path (64, 2,048 and 6,144 inputs, including partial output tiles) and shared F32 transposed path (padded strides and partial tiles). The direct packing test checks unaligned BF16 and F32 storage. `bash scripts/vulkan-shaders.sh check` verified the manifest, rebuilt shaders and validated SPIR-V. The default float and packed paths keep their original dispatch.
- A real Vulkan session test ran short, 39-token and short prefixes plus acoustic advance with the same loaded network. Both LM states agreed within 1e-5 on the repeated request. No new static uploads appeared after the first request. The standalone CLI integration suite passed 3/3 and the model library suite passed 19/19 with and without Vulkan. Formatting and the default audit passed.
- `cargo test --locked --profile release-fast --lib` on `387c1bc` yielded 2,259 passed, 157 ignored, 1 failed. Before this follow-up `31c7fb5` yielded 2,276 passed, 159 ignored, 1 failed. The new result was 2,280 passed, 160 ignored, 1 failed. The same assertion in `ops::attention_value::tests::the_token_outer_form_matches_the_dimension_outer_one_bitwise` failed each time with 3236000121 vs 3236000120 at element 8. Its implementation and assertion are unchanged.

## Natural stop and service behavior

The BF16 natural-stop fixture produced 30,720 samples and decisions `[0, 0, 0, 1]` on all three backends, matching the official reference. The spectral cosine exceeded 0.99999 on each backend. See [performance.json](performance.json) for untraced timings and separate traced execution counts and [the same-host comparison](../../../docs/develop/VOXCPM2.md) for measurement scope and transfer costs.

| Backend | Latent relative RMSE | Float waveform relative RMSE | Worst PCM relative RMSE across CLI, HTTP WAV, raw and streamed PCM | Maximum stop logit error |
| --- | ---: | ---: | ---: | ---: |
| CPU | 3.4821e-6 | 8.0687e-6 | 3.1133e-4 | 1.9074e-6 |
| Auto | 3.7117e-6 | 9.3349e-6 | 3.1804e-4 | 1.5259e-5 |
| Vulkan | 3.7117e-6 | 9.3349e-6 | 3.1804e-4 | 1.5259e-5 |

With both Vulkan ICD variables set to a missing file, Auto executed 610 CPU and zero GPU projection groups per combined request. The CLI, `--serve` WAV and incremental PCM passed the same-weight comparison (worst PCM relative RMSE 3.554e-4). Strict Vulkan rejected startup with exit codes 1 (CLI) and 2 (server). The loopback tests verified model discovery, an unavailable chat route (404), concurrent speech rejection (429), cancellation after the first patch and a subsequent successful request. The slot was available again after 0.21 seconds on both Auto without an ICD and strict Vulkan with a device. Negative cases covered invalid text, seed, sampling bounds, model ID, format, unsupported fields, malformed conditioning, incomplete pairs and tokenizer-only aliases (400).

## Review follow-up

On 2026-12-24, the branch was merged with upstream `94bbd898` and tested on
the same Apple M4. The older head `6df60da2` had eight successful checks in
[PR CI run 49729011226](https://github.com/Liyulingyue/rust-model-inference/actions/runs/49729011226).
The new upstream CPU library baseline was 2,459 passed, 193 ignored and one
failed, the same one-ULP attention-value assertion documented above.

- The 4 CLI integration tests passed. The added cases use a metadata-only GGUF
  to check that oversized text, a blank instruction and a PCM16 WAV over 30
  seconds produce input errors before model loading. The default audit passed
  with 172 tracked types. The nine binary targets match upstream. All Vulkan
  shaders passed the manifest, rebuild and SPIR-V checks.
- On the real BF16 combined request, strict Vulkan and Auto without an ICD
  each passed the CLI WAV, HTTP WAV, raw PCM and streamed PCM comparisons.
  Worst PCM relative RMSE was 3.5490e-4 and 3.5539e-4 respectively. While a
  stream was active, a malformed reference returned 400 and a valid competing
  request returned 429. Both services accepted a valid one-patch request
  after disconnect. CLI and server rejected strict Vulkan without an ICD.
- Sending a buffered request with the returned `x-audio-seed` reproduced
  the WAV when all other parameters matched. An unknown output format and
  an incompatible streaming WAV request returned distinct 400 errors.
