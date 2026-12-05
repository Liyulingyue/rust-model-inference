# Sophon-Realtime-32B-Tag validation

**Experimental, partial adaptation.** The CLI and HTTP fixtures cover text, image, video, audio, JEV and speech output. Native realtime WebSocket replays cover camera and voice input, barge-in, short backchannel continuation, session resume and speculative replies. The [coverage matrix](coverage.json) records the measured artifacts, numerical gates, actual compute paths and outstanding combinations. Historical image results identify the F32-storage asset with Q8-prepacked linears separately from the lossless vision export.

ModelScope revision: `990d6a74bbf15c1765a6f7736fa839f423fd5b59`.
Official Sophon reference: `541d83c29ca68dd5235d2e344a2b72d29e6299c2`.
Talker scheduler/cleaner reference: `adventists-ai/sophon-realtime` `ffe67b0b239b45f359e618cff0747fb66357d4df`; `talker_tag.py` and `proc.py` are checked against the declared SHA256 values, and the tokenizer wrapper is separately SHA256-pinned.
Official DuplexJev reference: `b851ea57ba48b351bb9381d6c16d6d10619a9d6b`.
Historical run host: authorized Linux/x86-64 EPYC 9334, AMD gfx1100 / 51,522,830,336 VRAM bytes, SSH port 33367, 2026-11-11 UTC. That host was subsequently retired.
Q6_K recovery host: replacement EPYC 9334 at SSH port 31344; its new CPU binary and reference provenance are recorded separately. For those historical runs, model assets and generated weights stay remote. On the replacement host, `/workspace/rust-model-inference` links to `/root/rmi-sophon-artifacts/repo` on the larger root filesystem; the separate workspace capacity is insufficient for widened reference weights.

## Contract and boundaries

The thinker is the released 64-layer Qwen3-VL decoder, with 5120 hidden values, 64 query heads, 8 KV heads, 128 head dimensions, 25600 intermediate values and 151936 vocabulary rows. Its vision tower has width 1152, 27 layers, projection width 5120 and DeepStack layers 8/16/24. The explicit Sophon source adapter validates the thinker contract and then exposes it to the unchanged Qwen3-VL implementation. The model-local adapter must not alter other architectures or decode weight types.

The source is compressed FP8 E4M3FN with channel scales and dynamic token-wise activation quantization. Converted GGUFs use standard weight-only kernels. Widening source weights is not a claim of native FP8 execution; source FP8 activation loss, export rounding/quantization and implementation error must be reported separately.

The audio component uses an 18-layer portable Qwen3-ASR encoder and an Ultravox stack-2 projector. Audio positions advance as ordinary text positions; they do not receive visual DeepStack values. The talker is CosyVoice3 with tag-aware speech tokens, a four-step distilled flow (no CFG), HiFT and per-voice prompts. No new executable target is permitted.

## Acceptance gates (declared before inference)

Tokenizer IDs, tensor shapes, source pins, special tokens, component matching and stream ordering are exact contracts. Floating-point reductions, FMA/SIMD, F16/BF16 storage and block quantization are assessed numerically, without a bitwise equivalence requirement.

For the thinker, compare every vocabulary logit for eight next-token prediction rows (the prompt-end row and seven teacher-forced continuations) against independent PyTorch execution of the **same exported weights**, with identical token IDs/positions and teacher-forced continuation. Record max absolute error, RMSE, relative RMSE, cosine, and greedy IDs/margins. F32: relative RMSE <= 0.001, cosine >= 0.999999. F16/BF16: relative RMSE <= 0.005, cosine >= 0.99998. Block-quantized kernels: relative RMSE <= 0.03, cosine >= 0.999. The cached reference executes one 15-token prompt forward and seven single-token forwards. The full-prefix reference executes one 22-token causal forward (prompt plus the first seven teacher IDs), then selects hidden rows 14..21 for the eight compared predictions; it does not recompute eight prefixes. These approximate gates follow the adjacent Qwen3-VL WeVisOne validation precedent; they are not claims of task quality. Greedy divergences require a first-divergence checkpoint/margin and a separate task-quality assessment. Evaluate export degradation against the widened source in addition to same-file implementation error.

The vision F32 comparison uses the same exported GGUF weights and unmodified official Transformers 4.57.6 `Qwen3VLVisionModel`, CPU/four threads, with no thinker constructed. Before inference its gates were fixed to relative RMSE <= 0.001 and cosine >= 0.999999, unchanged from the F32 table. Compare the input, all 27 blocks, three DeepStack planes and final projected output in order, recording the first failing checkpoint if any. The fixed red 32×32 image uses the source pixel budgets 65536/16777216 and mean/std 0.5, producing a 256×256 image, 256 raw patches and 64 projected rows.

The audio reference executes the pinned standalone portable Qwen3-ASR encoder and the pinned Ultravox projector operations with the same independently dequantized GGUF. Before the first Rust comparison, mel gates are max absolute error <= 0.001, relative RMSE <= 0.0001 and cosine >= 0.99999999; encoder and projector gates use the thinker precision table above. These gates allow the existing FFT/SIMD reduction differences and separate quantized activation error from export degradation. Compare a short clip, the 100-frame CNN boundary, the 800-frame attention boundary and the 3000-frame processor boundary. Remove only per-chunk reference padding when comparing packed Rust checkpoints; do not remove real silence or tail samples. These component checks do not establish speech understanding or speech quality.

Flow/HiFT gates were fixed before their first Rust comparison: every intermediate has relative RMSE <= 0.001 and cosine >= 0.999999; waveform has relative RMSE <= 0.01, cosine >= 0.9999 and max_abs <= 0.01. These same-file component gates are retained for all requested precisions. Task/perceptual quality needs separate evaluation. No threshold was relaxed after a failure.

## Numerical evidence

The previous opening statement claiming no numerical or end-to-end result is superseded by these measured results. The earlier WIP entries were never acceptance claims.

| Scope | Measured result | Gate/status | Evidence |
| --- | --- | --- | --- |
| Thinker F32, 15 prompt tokens, eight prediction rows | max rRMSE 5.26640777e-6; max_abs 6.49094582e-5; min cosine 0.999999999986; eight greedy IDs equal | PASS, same weight-only GGUF, F32 KV | [thinker-results.json](#numerical-evidence) |
| Thinker BF16, eight steps | max rRMSE 6.21107969e-6; max_abs 6.65783882e-5; min cosine 0.999999999982; eight greedy IDs equal | PASS, same-file full-prefix independent reference, F32 KV | [thinker-results.json](#numerical-evidence) |
| Thinker F16, eight steps | max rRMSE 0.0007700263; min cosine 0.9999997111; eight greedy IDs equal | PASS, same-file full-prefix F32-activation reference, F32 KV | [thinker-results.json](#numerical-evidence) |
| Thinker Q8_0 | all eight greedy IDs equal, but cached plain reference step7 rRMSE 0.0373595 and runtime/full-prefix max 0.0376868 exceed 0.03 | FAIL under original raw-logit gate; offset/top5 diagnostics do not change acceptance | [thinker-results.json](#numerical-evidence) |
| Thinker Q4_K, full-prefix reference | all eight greedy IDs equal; seven raw-logit rows fail in both references. Plain max rRMSE 0.110942615 / min cosine 0.996453565; runtime-QDQ max rRMSE 0.12492431 / min cosine 0.9923419152 | FAIL under original gates; the first operator divergence is still under investigation | [thinker-results.json](#numerical-evidence) |
| Vision F32 lossless, fixed red image, CPU/four threads | 32/32 checkpoints; worst rRMSE 1.26997018e-5, max_abs 0.00047492981, min cosine 0.9999999999195905; first divergence null | PASS against official Transformers 4.57.6, same exported weights; encoder fixture only | [vision-results.json](#2026-12-03-q8_0-still-image-alignment-and-http-usage) |
| Shared default vision, historical Sophon F32-storage asset | projected and three DeepStack plane SHA256 values unchanged before/after opt-in; 327680 values per plane | PASS, bitwise default-path regression; other models' real vision assets unavailable | [vision-results.json](#2026-12-03-q8_0-still-image-alignment-and-http-usage) |
| Thinker Q4_0, runtime-QDQ full prefix | max rRMSE 0.0654767168; min cosine 0.9978627670; 4/8 numerical rows fail, same-file greedy 8/8 | FAIL; exported token history also differs from historical F32 | [thinker-results.json](#numerical-evidence) |
| Thinker Q4_1, runtime-QDQ full prefix | max rRMSE 0.0382384203; min cosine 0.9993094620; 2/8 numerical rows fail, same-file greedy 8/8 | FAIL under unchanged gates | [thinker-results.json](#numerical-evidence) |
| Thinker Q5_K, runtime-QDQ full prefix | max rRMSE 0.08472909; min cosine 0.9965598579; 7/8 numerical rows fail, same-file greedy 8/8 | FAIL under unchanged gates | [thinker-results.json](#numerical-evidence) |
| Thinker Q6_K, replacement port 31344, runtime-QDQ full prefix | max rRMSE 0.1524552110; min cosine 0.9883425540; 7/8 numerical rows fail from step 1; same-file greedy 8/8 | FAIL under unchanged gates; new binary/export identity, retired-process outcome remains UNKNOWN | [thinker-results.json](#numerical-evidence) |
| Audio F32/BF16, short and both sides of CNN/attention/processor boundaries | 14/14 cases; max mel rRMSE 7.819e-6; encoder 1.28043e-4; projector 1.01639e-4 | PASS | [audio-results.json](#2026-12-01-audio-encoder-and-projector-activations) |
| Audio F16 | runtime-QDQ encoder rRMSE 0.001481; projector 0.001094 | PASS for runtime-QDQ; plain F32-activation reference FAIL remains visible | [audio-results.json](#2026-12-01-audio-encoder-and-projector-activations) |
| Quantized audio | encoder/projector final gates fail for all six block formats | FAIL; do not infer acceptance from same-input projections | [audio-results.json](#2026-12-01-audio-encoder-and-projector-activations) |
| Talker F32 | all 81 logits rows/controls/greedy decisions; 77 speech tokens and EOS; max rRMSE 2.66328396e-6 | PASS | [talker.md](talker.md) |
| Short Flow/HiFT F32 | all 15 checkpoints; flow mel rRMSE 9.44775e-6; waveform 1.32167e-5 | PASS | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech) |
| BF16 talker and short Flow/HiFT | same-file component checks pass; autonomous talker matches F32 | PASS in covered fixture | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech) |
| F16 talker, legacy prepared-input rounding | numerical rows pass; step 51 greedy mismatch, runtime-QDQ reference margin 0.00071907 | Overall FAIL under unchanged discrete gate; retained as historical | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech) |
| F16 talker, opt-in F32 prepared activations | all 81 rows; max rRMSE 4.45308760e-6, max_abs 0.0000925064, min cosine 0.99999999999235; step 51 and every greedy ID agree | PASS in covered fixture; F16 weights, F32 prepared activations | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech), [talker.md](talker.md) |
| Quantized Flow | all six block formats pass 15/15 short component checkpoints on CPU, Auto and strict Vulkan with F32 activations | PASS in the short fixture | [flow-activation-results.json](#2026-12-01-packed-vulkan-flow-projections) |
| Quantized talker, current short fixture | CPU, Auto and strict Vulkan each match 19/19 logits and greedy IDs for all six block formats, including Q4_1 with F32 activations | PASS on M3 Max; the fixture reaches its 18-speech-token cap | [packed projection comparisons](#2026-12-01-talker-packed-projections-and-connected-speech), [Q4_1 retest](#2026-12-01-q4_1-talker-and-connected-waveform-retest) |
| Extended F32 nonfinal | 15 checkpoints pass; max rRMSE 1.46377e-4 | PASS | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech) |
| Extended F32 64-frame fixture | HiFT stage0 rRMSE 0.00110145034 > 0.001; final waveform rRMSE 0.00360077 / max_abs 0.000727881 passes waveform gate | Overall FAIL; final waveform does not hide intermediate failure | [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech) |
| Standalone F32 CLI TTS, brand_zh | 77 speech tokens, EOS, 73,920 samples at 24 kHz; WAV SHA256 9a1e2129d2922916e0c596e9ac5e52d9f9fad7c7e9d89fecf53c185b48a9e80d | Executed; initial nonstream binary before subsequent fixes | [performance.json](performance.json) |
| Standalone F16 CLI TTS, brand_zh | 77 speech tokens, EOS, 73,920 samples at 24 kHz; WAV SHA256 0a8e98dbc28b26296fbff09dc22d3c5827c54e56f3008e2a675ffcb2f4050e1f | Functional pass with opt-in F32 prepared activations; timing is not capacity evidence | [performance.json](performance.json), [talker.md](talker.md) |

Q8 same-input projection probes pass 12 audio operations (maximum rRMSE 4.9271e-7) and the real talker first-layer Q/K operations. The legacy Q8_0 audio export exceeded the per-tensor conversion budget at layer 0 `fc2.weight` (rRMSE 0.0105698 > 0.01). The updated export preserves this matrix in its source BF16 format. [Export measurements](#2026-12-01-audio-encoder-and-projector-activations)

## Coverage matrix

[coverage.json](coverage.json) enumerates each capability × format × compute policy × supported KV format, with independent CLI/HTTP/numerical states. `Implemented / not run` is not a verification pass. `strict rejected` is error handling, not device support. Component checkpoint tests do not stand in for CLI/HTTP inference.

| Capability | CLI | HTTP | Implementation | Verification boundary |
| --- | --- | --- | --- | --- |
| Text generation | ordinary prompt/Jinja path | chat/completions, messages, responses; SSE and batch | Implemented | F32/F16/BF16 independent Oracle passes; Q8_0/F16-KV CPU CLI and HTTP batch/SSE pass; other formats remain separate |
| Vision | --image / --mmproj | ordinary image chat / image JEV | Existing Qwen3-VL runtime; explicit F32 lossless opt-in with default behavior retained | CPU lossless encoder Oracle 32/32 PASS; final Q8_0 thinker/F16-KV plus lossless F32 vision passes all nine CLI/HTTP checks, including batch/SSE, single/grouped JEV probability equality and context preflight. Historical Q8-prepacked vision evidence remains separate |
| Audio understanding | --audio / --mmproj audio component | /v1/audio/chat, batch and SSE | Implemented | F32/BF16 component boundaries pass; mixed Q8 thinker/F32 audio S2S stage executes in CLI/HTTP |
| Text/image candidate scoring | --jev | /v1/jev/score, /v1/jev/image | Explicit thinker adapter; shared scorer | Q8_0/F16-KV CPU text/image single and grouped CLI/HTTP probability differences are zero in covered fixtures |
| Audio candidate scoring | --jev --audio, single and grouped scoring | /v1/jev/audio and /v1/jev/audio_grouped | Shared audio encoder and resident logits | Matching Q4_0 and Q8_0 pass single and grouped CLI/HTTP on RADV with F16 KV. Both also pass CLI/HTTP agreement on M3 Max CPU and Auto with F32 KV. Their cross-policy probabilities exceed the historical `1e-7` limit. |
| Tagged speech output | --tts, packaged --voice | /v1/audio/speech; WAV/PCM, batch and PCM SSE | Implemented | F32 CLI and HTTP WAV/PCM/SSE/disconnect pass; numerical/long-speech limits remain |
| Speech-to-speech | --audio plus --tts-model/--tts-mmproj | /v1/audio/chat with output_audio:true | Implemented as audio-to-text followed by synthesis | Mixed Q8 thinker/F32 audio+speech CLI/HTTP batch/SSE pass; 17280 output samples |
| Image and audio | --image with --audio and split projectors | /v1/audio/chat and both audio JEV routes accept images | Shared Thinker prefill with image M-RoPE and DeepStack | Q4_0 Thinker/audio, F32 vision and F16 KV pass CLI, HTTP batch/SSE and both JEV modes on three compute policies |
| Video | --video / --mmproj; --jev for scoring | /v1/video/chat, /v1/jev/video and /v1/jev/video_grouped | Shared video sampling, resize, timestamps and visual prefill | M3 Max Q4_0 Thinker, F32 vision and F16 KV pass CPU and strict Vulkan CLI/HTTP chat, plus both JEV modes on strict Vulkan. |
| Video, image and audio | --video, --image, --audio with split projectors | video and audio chat and JEV routes accept all three attachments | Shared prefill places each visual grid and its DeepStack rows at the corresponding prompt position | M3 Max strict Vulkan CLI, HTTP batch and SSE return the correct video color with Q4_0 Thinker/audio and F32 vision. |
| Live full-duplex input/output, text starvation timing, interruption | server with `--realtime-vad` and the WebSocket replay client | `/v1/realtime`, `/v1/duplex` | WebSocket transport, incremental Talker, Silero, turn scoring, speculative replies, backchannel continuation and reconnect implemented. | Short speculative and reconnect replays pass on RADV across CPU, Auto and strict Vulkan. Strict MoltenVK also passes reconnect during a linked backchannel reply. Long-speech and remaining precision and policy combinations are tracked separately. |
| Native dynamic FP8 activations | standard weight-only GGUF | same | Shared storage and device kernels pending in layer 2 | CPU prototype failed 7/8 source-FP8 logit rows. Strict Vulkan rejected the weight format. [Prototype results](#2026-12-03-source-fp8-prototype) |
| Grouped candidate scoring | --jev-multi / --jev-block for text/image/audio | /v1/jev/grouped, /v1/jev/image_grouped and /v1/jev/audio_grouped | Implemented with shared grouped core, resident runtime and pinned template; nonfinite option scores are rejected before inference | Covered Q8_0 text/image HTTP groups match CLI. Mixed Q6_K thinker/F32 audio CPU single, block_choice and default multi_select CLI/HTTP probability differences are zero; other format/backend rows remain not run |
| Vulkan | explicit component offload plus existing thinker resident runtime | same model implementation and runtime gates | Audio/Talker/Flow/HiFT mixed execution and resident Thinker decoding with F16 KV | Q4_K, Q5_K and Q6_K pass the independent text logits and CLI/HTTP text and JEV runs on RADV. Other combinations are tracked in the matrix. |

All nine requested formats are F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K. Eligible matrices use the repository's existing SIMD/prepared-row kernels; accumulation is F32, with per-kernel input QDQ. HiFT stays F32 in every requested export because its tensors do not meet the shared block-quantization policy. Vision stores F32; pure F32 computation additionally requires the new boolean `clip.vision.preserve_f32=true`. Historical exports without that key prepack aligned linears to Q8_0 and dynamically quantize their inputs, with F32 fallback for the 4304-wide FFN-down input. Thinker KV supports F32/F16; talker KV is F32. No new format, backend library or binary target was added.

## Shared changes and review fixes

- F32 static weight borrowing is explicit opt-in on `TensorSource`, default false. Only the Sophon thinker adapter enables it, and the unchanged Qwen3 model retains its adapter/source Arc. Owned behavior remains the default for FunASR/FSMN and other existing callers. A lifetime/drop regression test covers the default path; a real Qwen3 F32 baseline/current comparison is recorded separately.
- The shared vision encoder recognizes only boolean `clip.vision.preserve_f32=true` as the new opt-in and reuses its existing lossless precompute path, without a Sophon-name branch or new API. The Sophon converter writes it; missing/false/wrong-type metadata retains the default, and existing WeVisOne compatibility remains. RED/GREEN tests cover conversion and real linear computation; the historical Sophon asset supplies the four-plane bitwise default regression. No other model's real vision regression is claimed.
- Shared audio upload decoding drains stdin/stdout/stderr concurrently, acquires request admission before expansion, and limits decoded samples before allocation grows beyond the budget. The no-ffmpeg PCM16 fallback now checks the same budget before reserving decoded storage. The existing unbounded public WAV decoder retains its behavior.
- HiFT reuses the upstream `RealFft::complex` / `inverse` methods; the earlier prototype spectrum/inverse helpers were removed during main integration. The existing power-spectrum path is unchanged; even/odd inverse tests pass.
- Shared Q4_K scale initialization fixes a nonzero-constant block reconstructed near 0.06669 instead of 1.00036. Independent payload tests cover the defect; old-model conversion/inference regression is tracked separately. Q5_K/Q6_K sampled encodings are unchanged.
- Streaming commits mel rows once. The original HiFT path replayed all committed history. A rolling HiFT window now retains the causal context and carries the excitation phase between chunks. [Streaming replay](#2026-12-03-bounded-hift-streaming)
- AudioChat uses the common text-backend accessor for ordinary chat and JEV. Single text/image/audio and grouped text/image scoring share resident logits, template and context/KV options, with invalid input (400) separated from runtime failures (500). Sophon text/image request preflight counts expanded image tokens before the encoder or KV allocation. Streaming and batch synthesis check cancellation per speech token, Flow block/Euler step and HiFT stage/resblock. AudioChat batch carries the existing disconnect guard through text callbacks and subsequent speech; audio encoder/prefill internals are not newly interruptible.
- Real image CLI/HTTP/JEV checks exposed a pre-existing shared image helper truncating projected rows at the vision-tower width (1152) instead of the projector output width (5120). The helper now validates `projection_dim` alignment and preserves every projected value and DeepStack row. The ordinary multimodal CLI did not use that truncation; its prior success did not establish the HTTP/runtime path. The added remote-weight regression and corrected entrypoints require the separately identified reviewed build.
- Real strict Q8 Vulkan requests exposed an obsolete shared `n_in > 16384` host check. The checked-in grouped/tiled shaders already iterate over input blocks; the Sophon FFN-down width is 25600. Only that cap is removed; format, block/stride, arena, u32 address and dispatch checks remain. Host RED/GREEN and production CPU-versus-device tests cover the Qwen3Ops prequantized dot recorder and prepared runtime at 1/3/33 rows, with tiled execution both disabled and enabled. The separate legacy `VulkanContext::matmul_q8_0` cap is unchanged. Full model/backend validation is distinct from these operator passes.

## Checks and artifact identity

The pristine same-host library baseline was 1625 passed / 22 failed / 222 ignored. The first implementation run had 1637 passed / the identical 22 failed names / 223 ignored. Historical failures are not new passes. Final-source results and the final artifact identities must be consulted before accepting later integration changes.

After an unrelated full `/tmp` caused additional file-creation failures, both builds were rerun with repository-local `TMPDIR` and `--test-threads=1`: pristine **1624 passed / 23 failed / 222 ignored**, reviewed build **1658 passed / the identical 23 failed names / 225 ignored**. No failure was hidden by comparing totals. The final follow-up snapshot (CLI `ae5951e7`, server `248a96ef`) then passed **1663 / the same 23 failed / 225 ignored**; no new failure names. Both snapshots precede integration with main `f553db2a`; its source and build are checked separately.

Local main-integration checks include the server suite (111/111), text runtime (7/7), Sophon (24 passed / 3 real-model tests ignored), FFT inverse (1/1), composed speech seed validation (1/1), audio grouped/single scoring (2/2), grouped templates (2/2), audio upload regressions (15/15), F32 ownership behavior, streaming mel/noise history, CLI component-pair validation, audio-JEV prompt/probability/nonfinite handling and HTTP 400/500 mapping. The Python Oracle suite was 29/29, then 31/31 after explicit thinker runtime-QDQ and cached/full-prefix calibration coverage. `cargo check` for both existing application binaries, formatting and diff-whitespace checks pass in the covered source revision.

The final main-integrated library run is **1682 passed / 23 failed / 232 ignored**, against upstream main `f553db2a` at **1643 passed / 23 failed / 229 ignored** on the same host and feature set. All 23 failed names match; there are no new failures, and neither complete suite is green. The final ordinary Qwen3 F32 CLI regression compares 4,558,080 logits across 30 records, with all token IDs and logit bits unchanged. Its distinct binaries are baseline `9e026996…` and integrated `a2f47bf1…`; the integrated server is `010a3f33…`. All 618 Rust/Cargo source-manifest entries matched that integrated build checkout. See [shared-regression-results.json](#checks-and-artifact-identity) for full identities and failed names. The final remote Python converter/Oracle suite passes 66/66 tests.

After the image-width and Q8 Vulkan review fixes, the protected reviewed binaries are CLI `1d6ebd0c…` and server `a4dec2b3…`, with a separate 618-input build-time manifest (`cd579b6d…`). The reviewed library run is **1683 passed / the same 23 failed names / 234 ignored**. Both 25600-wide device runs pass their declared numerical bounds (observed max_abs/max_rel are zero in this fixture); the real vision asset test passes. Its actual `image_min_pixels=65536` expands the 32×32 fixture to 64 tokens: 327680 projected values, whereas the old helper dropped 512. The reviewed ordinary Qwen3 F32 regression independently repeats all 30 records / 4,558,080 values with zero bit changes against the upstream binary. Earlier integrated evidence above remains valid for its own artifact and does not silently identify the newer build.

The separate **vision-lossless** snapshot has CLI `13d4970a…`, server `5e782d1b…` and 618-input manifest `124a0bf3…`. It passes the new opt-in test and the fixed red-image encoder fixture; full lib is **1684 passed / the identical 23 failed names / 234 ignored**, and the converter/vision Oracle Python suite is 20/20. The new `vision-lossless-mmproj-F32.gguf` SHA256 is `38c73644e80b490e5d2ab1669cb0202d97f570f14f9bd8d70166145f411400a0`; all 352 tensor payloads match historical `mmproj-F32.gguf` (`75a9be7a…`), with only the opt-in metadata added. Its independent 32/32 numerical pass and the historical default's four-plane bitwise regression are in [vision-results.json](#2026-12-03-q8_0-still-image-alignment-and-http-usage). These direct encoder checks retain their own artifact identity; subsequent lossless CLI/HTTP image and single/grouped JEV passes use the fallback-reviewed build below. Auto/Vulkan vision remains pending. Raw arrays stay remote. Timings overlap compilation and are not an isolated speed comparison.

A baseline checkout and the current checkout briefly shared a Cargo target directory: an apparently successful current build reused the baseline CLI SHA. That artifact is explicitly rejected as current-source evidence. Final builds use an isolated target directory, verify the binary hash/source markers, and keep protected baseline/current copies. No extra Cargo executable target is introduced: baseline/current `cargo metadata` both report the same nine names and paths. Main integration preserves upstream Mage/Nemotron/vision behavior. A real entrypoint run caught `--seed` being rejected with `--tts-model`; the shared validation now accepts this scoped speech mode and still rejects an unscoped seed. The first audio test fixture was 24 kHz without ffmpeg; the corrected remote fixture uses independently resampled 16 kHz PCM16. These failures remain separate from numerical results.

The final CPU audio/S2S smoke fixture uses **Q8_0 thinker with F32 audio, talker, Flow and HiFT**, not an all-Q8 configuration. CLI and HTTP single audio-JEV probabilities agree exactly in the corrected fixture; CLI grouped audio-JEV also executes. S2S CLI and HTTP batch both emit 17,280 samples at 24 kHz with WAV SHA256 `35d8f0f40b74f0e4831b022125d18e66581befb45d931869d690e5e226130d2a`; HTTP S2S streaming emits two PCM chunks totalling the same sample count. Ordinary text chat through the composed audio backend passes batch/SSE and pre-SSE context rejection. The first harness used an invalid JEV JSON flag and an unloaded HTTP model name; the corrected run passes and the original failures are retained as harness errors, not numerical or product failures. Full commands, component formats and artifact identities are in [entrypoint-results.json](#coverage-matrix).

Final integrated standalone F32 TTS HTTP emits 73,920 samples in WAV and PCM, streams eight PCM chunks, and releases admission after disconnect. Its batch WAV SHA256 remains `9a1e2129d2922916e0c596e9ac5e52d9f9fad7c7e9d89fecf53c185b48a9e80d` after the upstream FFT integration. These deterministic waveform checks complement the independent numerical fixtures; no perceptual-quality conclusion follows from them.

The reviewed CPU image suite executes all nine checks: CLI generation and single/grouped JEV, HTTP single/grouped JEV, ordinary batch/SSE and context rejection. Both JEV maximum CLI/HTTP probability differences are zero. This used the historical `mmproj-F32.gguf`: F32 storage alone did not preserve F32 computation, because the shared default prepacked aligned linears and their activations to Q8. Those functional passes remain valid but are not pure F32 vision numerical evidence. A separate explicit precision opt-in and new asset preserve the existing lossless path; its measurements are recorded separately.

The reviewed strict Vulkan text request genuinely reaches the resident device decoder (714 submissions, 707 static uploads, 33,985,213,504 uploaded bytes). The obsolete 16384-width rejection is gone. The unchanged model contract rejects logit 0: GPU 15.791617 versus CPU 15.846221, absolute error 0.054603577 and relative error 0.003445842. The existing absolute/relative tolerance is 0.002; it was not relaxed or bypassed. Peak allocation is 35,433,457,200 bytes, so this result is a numerical failure rather than device-capacity evidence. The script stops before the subsequent vision GPU case. Earlier Auto checks passed by CPU fallback under the old width cap; they do not validate the reviewed build's fallback reason.

The final **fallback-reviewed** CLI is `eb97c833…`, server `18a8a7d6…`, with 618-input manifest `5701ac90…`; every manifest input matches this checkout. Full lib is **1685 passed / the same 23 failed names / 234 ignored** against upstream main, with no new failed names. The Python converter/Oracle suite passes **68/68**. The final ordinary Qwen3 CPU regression again compares all 30 records / 4,558,080 logits, with token IDs and every F32 bit unchanged. These unchanged-old-model checks do not impose bitwise acceptance on the new lossy paths. See [shared-regression-results.json](#checks-and-artifact-identity).

A real Auto HTTP 68-token JEV run exposed a shared fallback defect: chunk 0..32 committed unvalidated device KV, chunk 32..64 lost the device, and only the failing chunk was recomputed on CPU. The result differed from CPU probabilities by **0.02338428422808647**. The session now saves `prefill_base` and replays the complete current input after Auto device failure, preserving previously committed context. Strict Vulkan still errors before replay. The CPU-only RED/GREEN fixture covers prefix lengths 0/2, poisoned current-input KV, full logits/KV, final length and a CPU replay error retaining the original device cause. This belongs in the shared session because the source adapter does not own chunk commits or KV rollback.

The final real Auto HTTP run again loses the device on **chunk 32..64**, then replays the complete input: the CPU probability difference is now **zero**. Batch/SSE chat text also agrees with CPU. Latest CPU/Auto CLI output agrees after real device submissions and contract fallback (10.18/35.07 seconds on the shared host; not a capacity/speedup benchmark). The unchanged complete Vulkan numerical gate still fails; successful fallback does not establish device numerical acceptance. Both original failure and fixed-artifact evidence remain in [entrypoint-results.json](#coverage-matrix).

The final lossless F32 vision asset (`38c73644…`) passes **all nine** image checks with the fallback-reviewed Q8_0 thinker/F16-KV binaries: CLI generation, single/grouped JEV, HTTP single/grouped JEV, ordinary batch/SSE and both context preflight cases. Both CLI/HTTP probability differences are **zero**. These functional passes complement the separately identified official 32/32 vision encoder Oracle, without turning the failed Q8 thinker gate or untested vision Auto/Vulkan rows into numerical passes. [vision-results.json](#2026-12-03-q8_0-still-image-alignment-and-http-usage) binds the distinct encoder and entrypoint artifacts.

GitHub CI for code commit `304d93a1` ([run 43052689644](https://github.com/Liyulingyue/rust-model-inference/actions/runs/43052689644)) is **not green**: Rustfmt passes; x86 code checks pass before the QEMU installation step, and both Linux jobs fail resolving `azure.archive.ubuntu.com` while installing QEMU or Vulkan dependencies. The QEMU-masked test and GitHub Vulkan compile/shader checks are not reached. This is an environment failure, separate from the already recorded remote build/tests and the genuine complete-model Vulkan numerical failure. Full step lists and captured log hashes are in [shared-regression-results.json](#checks-and-artifact-identity).

The subsequent evidence checkpoint `3e9b227c2` has unchanged Rust/Cargo input hashes and **all three CI jobs pass** ([run 43062461115](https://github.com/Liyulingyue/rust-model-inference/actions/runs/43062461115)): Rustfmt, x86 dispatch regressions including the previously unreached QEMU checks, and Vulkan compile/shader/device regressions. This supersedes the earlier environment blocker for this code snapshot; it does not supersede any failed real-model numerical gate. The captured job/report identities are under `ci_recovery_checkpoint` in [shared-regression-results.json](#checks-and-artifact-identity).

The historical Q6_K reference was running when SSH to port 33367 began returning `Connection refused`. Its result/exit and Rust trace/provenance were not recovered; the reported Rust exit zero and 19.607 seconds alone do not establish numerical acceptance. The user supplied replacement port 31344, which has no retained assets. The initial 16 thinker shards and six small files passed size/SHA256 verification, but conversion preflight exposed an additional `thinker/visual.safetensors` entry opened by the existing reader. That first conversion error is retained; the missing file was downloaded and verified without changing the converter. The combined 23 files (35,935,130,322 bytes) come directly from the same pinned ModelScope revision. A new Q6_K export and comparison use separate directories, binary identities and provenance; they cannot resolve the retired process's unknown outcome. Q5_K and earlier recovered results remain preserved, and model weights/raw artifacts have not been copied to the Mac.

The replacement-host CLI is `54c1792d…`, built with Rust 1.99.1, `release-fast`, CPU plus `parity-trace` and default features disabled. Build, help, dynamic linking and the CPU prefill replay fixture all exit zero (one fixture passed); all 618 Rust/Cargo input hashes match the fallback-reviewed source before and after compilation. This new build check does not repeat or replace the historical complete library, HTTP or GPU results. Its report/manifest hashes and the recovered archive-helper error are recorded under `q6_resumed_31344_build` in [shared-regression-results.json](#checks-and-artifact-identity).

The fresh Q6_K export is `c7baf117…`, 26,894,734,464 bytes, with 450 Q6_K and 257 F32 tensors. Rust completes eight prediction rows in 14.523 seconds; the independent runtime-QDQ/full-prefix reference exits 1 with a complete result because seven numerical rows fail (first failure step 1), maximum rRMSE 0.1524552110 and minimum cosine 0.9883425540. Same-file greedy IDs agree 8/8 and the Rust teacher history matches historical F32, which does not turn the failed raw-logit gate into a pass. Reference forward/process wall times are 362.348/661.527 seconds; these are validation timings with different arithmetic/batching and setup costs, not a throughput comparison. All six block formats now have CPU/F32-KV numerical records and all retain failed gates; the retired Q6 process's outcome remains separately unknown.

The replacement-host Q6_K first-layer probe now records the FFN boundaries as well. Eight same-Rust-input checks (Q/K, attention output plus residual, FFN norm, gate/up, SiLU product and down) pass the diagnostic F32 gate; projection rRMSE is at most `9.74352e-7`. The SiLU product has rRMSE `2.60885e-8` and changes no downstream Q8_K codes in this fixture, so the earlier SiLU hypothesis is not supported. No production arithmetic or default SIMD path was changed.

The earliest observed discrete divergence is after the initial RMSNorm: its rRMSE is `2.46249e-8`, but row 5, column 868 scales to `-28.500001907348633` versus `-28.499996185302734`, yielding Q8_K codes `-29` and `-28`. Changed codes increase from 1/81920 at that boundary to 442/81920 at FFN norm and 7788/409600 at the down input. This establishes rounding-threshold propagation in the first layer; it does not prove every later-layer kernel or the complete model correct. The temporary trace build preserves all 2,430,976 shared logit bits against the protected production binary, and its source was restored before the subsequent HTTP work. This preservation check does not impose bitwise acceptance on lossy paths. The original eight-step Q6_K numerical FAIL and all thresholds remain unchanged. See `first_layer_diagnostics.ffn_boundary_31344` in [thinker-results.json](#numerical-evidence) for the distinct probe binary, source manifest, commands, script/result hashes and limits. All raw arrays remain remote.

The **grouped-audio** follow-up has protected CLI `e842da75…`, server `88206ac9…` and a distinct 618-input manifest `f8f9e99c…`. On replacement host 31344, the real single, block-choice and default multi-select CLI/HTTP pairs all pass with probability differences **zero** against the predeclared `1e-7` absolute tolerance; seven invalid HTTP requests return 400. This uses Q6_K thinker + F32 audio, CPU/F32 KV and a 250ms synthetic tone. It verifies protocol/probability consistency, not matching-format numerical acceptance, speech understanding, Auto or Vulkan. The initial harness incorrectly parsed the plain-text `/health` response as JSON and exited before scoring; the stopped-server failure record and completed CLI results are retained, and only HTTP was resumed. [entrypoint-results.json](#coverage-matrix) binds the result, script, inputs and artifacts.

Self-review also exposed grouped `description:value` options accepting NaN/inf and returning invalid JSON scores. The shared parser now rejects nonfinite values before inference for CLI and HTTP. Route RED (404 versus 200) and parser/HTTP RED (accepted nonfinite value, 200 versus 400) become GREEN. Server tests pass **112/112**. The same-host CPU-only `--no-default-features --features parity-trace` full-library baseline is **1566 passed / 16 failed / 106 ignored**, current **1568 / the identical 16 failed names / 106 ignored**; no failures were added or removed, and neither full suite is green. These counts are separate from the historical Vulkan/full-feature configuration. Both existing apps build, help exits zero, and all 618 Rust/Cargo input hashes match before/after build and inference. Full names, logs, transfer-preflight recovery and build identities are in `grouped_audio_31344_review` in [shared-regression-results.json](#checks-and-artifact-identity); numerical kernels and Python tools did not change.

Code/evidence checkpoint `ef0a969` passes all three jobs in [CI run 43074410523](https://github.com/Liyulingyue/rust-model-inference/actions/runs/43074410523): Rustfmt, x86 dispatch regressions and Vulkan compile/shader checks. Its 618 Rust/Cargo hashes still match the grouped-audio build. A separate Q6_K/**F16 KV** CPU run then completes eight Rust prediction rows in 15.987 seconds with the same Rust teacher IDs as the earlier F32-KV run. The independent cached/runtime-QDQ reference was observed running as PID 34613 before SSH stopped working; its result and exit are **uncollected/UNKNOWN**, not a pass or numerical failure. The local transport report records both en0-bound refusal and direct SSH closure without assuming whether the host was stopped, restarted or moved. On restored access inspect the original process/results before launching another reference. See `rust_execution_only` in [thinker-results.json](#numerical-evidence) and `ci_grouped_audio_checkpoint` in [shared-regression-results.json](#checks-and-artifact-identity). All earlier numerical failures/gates remain unchanged.

## Remaining verification and implementation

1. Complete the remaining format, KV and entrypoint comparisons in the [coverage matrix](coverage.json) using the existing numerical gates.
2. Timed video with audio and short duplex sessions have native replays. Longer cancellation and backchannel scenarios, the remaining device-policy replays, and broader speech quality still need verification. Native FP8 activation remains a model follow-up.
3. The Sophon Thinker supports resident Vulkan with F16 and F32 KV. The F32 path has M3 Max replays in the fast tier. More format and device combinations remain in the matrix, including the NVIDIA GB10 repeatability retest.

The timings in [performance.json](performance.json) are from the recorded validation runs. They include release-fast builds, possible paging and workloads sharing the host.

The earlier draft incorrectly classified shared Qwen3-VL/DeepStack Vulkan support as missing. Source review confirmed the existing resident decoder implements both and requires F16 KV. Audio/HiFT orchestration was still missing at that checkpoint; the 2026-11-19 implementation below supersedes that component gap. Hardware visibility or eligibility alone is not a validation pass.


## 2026-11-19 M3 Max Vulkan implementation and self-review

This update supersedes the earlier missing audio/speech device-kernel status, **not** any failed complete-model numerical gate. Upstream `main` is merged through `28788d19a16fe170ba2080f7d2ea2983be45acba` (local merge head `905334181`). The host is Apple M3 Max / 64 GiB / MoltenVK, four threads, `release-fast`, features `vulkan,parity-trace`. The user subsequently authorized local weights under `/Users/gouzi/Documents/git/rust-model-inference/models/`; historical remote evidence retains its own host and artifact identity.

The fixed ModelScope manifest has 68 entries / 44,614,289,807 bytes. All 47 locally downloaded source files / 40,331,024,711 bytes pass size/SHA256; the omitted original ONNX/base-checkpoint and demo files are listed separately. All thinker shards and the independently indexed `visual.safetensors` are present. The sixteen main shards contain no visual tensors; the converter documentation now states this correctly. Range downloads keep their state, verify Content-Range, and publish only after the complete hash matches. TLS 1.2 and direct HTTPS resolved the final visual transfer without disabling certificate verification.

New artifacts use the existing streaming converter:

| Asset | Bytes | SHA256 |
| --- | ---: | --- |
| thinker-Q4_0.gguf | 18,448,424,064 | `7149d9db0dc60aaecdf41152f8b882e7a4f72af1ee8d575486e45f7fae7b4bac` |
| vision-lossless-mmproj-F32.gguf | 2,381,090,144 | `38c73644e80b490e5d2ab1669cb0202d97f570f14f9bd8d70166145f411400a0` |

The vision file is byte-identical to the separately validated lossless asset, so its official 32/32 encoder result retains the same artifact identity. The new Q4 thinker text CPU/F16-KV CLI executes two tokens. Strict Vulkan uploads 707 static tensors / 17,993,446,464 bytes and records eight submissions, then **fails** its existing model contract: logit 0 GPU `14.718691`, CPU `14.58703`, absolute error `0.13166046`, relative error `0.009025858`. The initial traced strict attempt was correctly rejected because resident decode forbids active parity tracing; the untraced rerun is the actual device evidence. This does not supersede the historical failed Q4 same-file Oracle or establish complete-model Vulkan support.

### Implemented scope

- Audio encoder/projector: GPU native projections, block attention and frontend spectrum/mel computation. Host padding, layout, normalization and pointwise functions remain explicit.
- Talker: reuse the shared dense projection-offload session, preserving biased Qwen2 attention/RoPE, F32 KV and the speech output head on CPU. The old Qwen3 constructors keep their default behavior.
- Flow: GPU projections, grouped causal convolution and chunk attention, with host Euler updates/pointwise functions. F16 explicitly preserves F32 prepared activations; the matching existing Oracle uses `--activation f32`.
- HiFT: GPU causal convolutions and STFT/iSTFT, with host layout, F0 excitation and pointwise functions. This is mixed execution, not a fully resident device pipeline.
- Strict errors propagate. Auto discards failed output, disables that component's device and recomputes on CPU; convolution fallback explicitly enters CPU scope to prevent re-entering legacy offload.

A shared initialization defect also required a bounded fix: the optional PiVo FP64 pipeline prevented ordinary projections from initializing on devices without `shaderFloat64`. Such devices now skip that optional pipeline, while PiVo attention itself explicitly rejects unsupported hardware. Three Yue2 convolution tests and the Q8 thread-partition test select CPU for their CPU reference; neither model's production logic changed.

### Numerical and entrypoint results

All **81** audio / Talker / Flow-HiFT × nine formats × CPU/Auto/Vulkan combinations execute. **29** pass their original matching-weight official component gates: all **27 F32/F16/BF16** combinations, plus Q4_K Talker CPU and strict Vulkan. Its Auto row still fails. All 27 Flow/HiFT combinations were rerun after the convolution review. Other block-quantized numerical/greedy failures remain failures, including CPU failures; no threshold was relaxed.

The short component fixture gives Flow and HiFT independent inputs (HiFT uses supplied synthetic mel). It is not a connected synthesis acceptance result. Full “你好。” / brand_zh / greedy / seed 0 produces 18 speech tokens and 17,280 mono 24 kHz samples. CLI and HTTP WAV/PCM have identical PCM within each backend; SSE emits two audio chunks plus a correct done event, and all three invalid request classes return 400. Final Auto and strict Vulkan waveforms agree on this fixture.

| Weight precision | Nonstream CPU/device rRMSE before convolution review | After review | Streaming after review | Unchanged waveform gate |
| --- | ---: | ---: | ---: | --- |
| F32 | 0.2347744 | 0.1703544, FAIL | 0.00622035, PASS | rRMSE <= 0.01; cosine >= 0.9999; max_abs <= 0.01 |
| F16 | 0.3166100 | 0.0463668, FAIL | 0.00304687, PASS | same |
| BF16 | 0.0154159 | 0.00767771, PASS | 0.00115835, PASS | same |

Self-review reproduced cancellation loss in the original convolution: a channel-local result of 32 became 1 on the device (rRMSE 0.96875). Contiguous kernels now reduce each channel separately; the regression passes without changing its gate. The original F16 Flow last-velocity failure (`0.001005 > 0.001`) was independently repaired by the explicit F32-activation mode, retaining F16 weight storage and unchanged gates.

The complete F32 failure was localized before that convolution fix: Talker IDs match, Flow mel rRMSE is only `2.6214e-5`, then HiFT amplifies it to waveform rRMSE `0.2347747`. Official HiFT on those two different inputs reproduces rRMSE `0.2347789`, while each same-input official/Rust comparison passes. After the fix, replaying identical real mel/source on CPU/device has rRMSE `4.33361e-6`; identical-spectrum iSTFT has `9.36666e-7`. This narrows the issue to input sensitivity and accumulated upstream differences. It does not turn F32/F16 full-pipeline failures into passes or establish perceptual/task quality.

### Regression and reproducibility

The post-main-merge full library snapshot is **1834 passed / 19 failed / 273 ignored** against a separate same-HEAD baseline at **1814 / 38 / 265**. All 19 current failed names are a subset of the baseline; **zero added failures**, 19 resolved. Baseline and modified builds use distinct target directories. This full-suite snapshot precedes the final Sophon-only convolution/fallback review; it is not relabeled as an execution of a later binary.

After that review, the latest protected library passes **31/31** small Sophon tests including real device checks, the Qwen2 Q/K/V-bias + F32-KV prefill/two-decode test, and the real identical-input HiFT replay. The latest ordinary Qwen3-0.6B-Q4_0 CPU CLI regression preserves token IDs and **3,950,336 F32 logit values / 28 records bit-for-bit** against protected base `4b95f3841`. That unchanged-old-model check does not impose bitwise acceptance on new lossy/GPU paths.

CPU-only library/apps check, Rustfmt, diff whitespace and both changed SPIR-V validation/readback checks pass. The original nine Cargo executable targets are unchanged. Clippy is **not green**: the latest build and same-HEAD baseline have the identical ten errors and 1948 warnings; the new visibility and divisibility warnings were corrected rather than suppressing baseline errors. All 830 Rust/Cargo/shader input hashes remain stable through the final build/checks.

The final CLI review also reproduced shared runtime contract diagnostics on stdout, corrupting Auto audio JEV JSON. Only the four runtime-connected diagnostic prints now go to stderr, including the K-quantizer path; the common check's numerical/error behavior is unchanged. A core-contract RED/GREEN run verifies the stream change on real Vulkan. The final ordinary Qwen3 regression still preserves the same 3,950,336 logits and IDs.

The new mixed Q4_0 thinker / F32 audio / F16-KV fixture completes eleven original CPU/Auto CLI/HTTP checks with a 250 ms synthetic tone. Batch and SSE produce the same text/IDs `[1188,52218]`; each backend's CLI/HTTP JEV probability difference is zero. The old Auto stdout is retained as invalid JSON, rather than stripped and counted as a pass. The final `manifestfix-cli` repeats the full Auto audio JEV request in 412.305 seconds: stdout parses directly as JSON, all contract diagnostics are on stderr, and probabilities are unchanged from the original JSON payload (maximum difference zero). Actual GPU frontend/projection/attention and resident-decoder submissions precede the recorded thinker contract failure and CPU replay; the protected HTTP process records 800 cumulative submissions. CPU and Auto choose B, but their probability difference is `0.0003300949465483427`, failing the retained `1e-7` probability comparison. Same-backend interface agreement therefore does not establish CPU/Auto or complete-model numerical acceptance. The four mixed-format rows are separate from the matching-format component matrix; the coverage file now has 556 unique rows. These runs are functional probes, not speech-understanding quality or matching-format Q4-audio acceptance.

Shader CI registration and the hash manifest were repaired as well. The final glslang-built F16 and optimized Sophon modules differ from the numerically validated modules **only in the SPIR-V header's generator identifier word**; all instruction, interface, constant, decoration and bound words are identical. Both changed modules pass validation and every manifest hash passes. The Sophon module is replayed bit-identically on the tested optimized artifact. Cross-toolchain body comparison is skipped for Sophon because glslang/spirv-opt versions can emit different valid instruction layouts. The complete shader script is **not locally green**: both the modified checkout and isolated unmodified baseline fail rebuilding `nemotron_moe_route.spv` at header bound byte 13 with local glslang 16.6. That unrelated module was not rewritten. The final rebuild uses a separate 832-input manifest including the shader script/hash manifest, and reruns the 31 small Sophon device tests and biased Qwen2/F32-KV regression.

[vulkan-results.json](#2026-11-19-m3-max-vulkan-implementation-and-self-review) binds distinct initial, F16-fix, reviewed, post-main, convolution-review and final fallback-review binaries to their own tests; it records failure checkpoints, model/input hashes, shader identities, source verification and all failed names. Historical runs are not relabeled with a later source fingerprint. [performance.json](performance.json) contains same-host CPU/device/reference validation wall times, with release-fast and concurrent-resource limitations; they are not deployment throughput or capacity claims.

Remaining acceptance work is explicit: F32/F16 nonstream synthesis, failed block-format/component/thinker numerical gates, resident K-format integration, the still-uncollected old remote Q6/F16-KV reference, broader speech/task quality and layer-2 session/native-FP8 features. The model remains **Experimental / partially adapted**.


## 2026-11-20 GPU alignment repair

The previous non-stream speech failures were reproduced and repaired on the M3 Max Vulkan path. The first mismatches were traced to four numerical contracts. RMSNorm rounded the compensated sum before division at width 5120. F32 projections used a tiled reduction that lost cancellation. Contiguous Flow convolution used a scalar reduction instead of the CPU SIMD order. Flow attention used online softmax rescaling and the host `f32::exp` result was one ULP away from the device exp on a real input. F16 F32-activation projections also selected 16 lanes where the native CPU path uses four NEON lanes or two eight-lane AVX2 streams.

The fixes retain the declared gates. RMSNorm now carries the quotient residual through division. Sophon F32 projections use the existing native dot reduction. Contiguous convolution reuses the existing `f32_dot.glsl` reduction and preserves scalar tails and dilated kernels. Device attention computes normalized probabilities before V accumulation with the existing accurate exp/division helpers. Sophon Flow CPU fallback uses F64 `exp` rounded once to F32 for the same contract. F16 F32-activation mode now selects the native CPU lane structure. Existing default F16 rounded-input behavior remains unchanged.

The corrected full non-stream fixture is `你好。`, voice `brand_zh`, greedy seed 0, 18 speech tokens and 17,280 samples at 24 kHz. The unchanged waveform gate is relative RMSE <= 0.01, cosine >= 0.9999 and max absolute error <= 0.01. The optimized Vulkan artifact reports F32 relative RMSE `4.6249149e-5`, F16 `4.8784055e-5` and BF16 `5.6769100e-3`. All three pass the gate. HTTP WAV/PCM and SSE pass for all three precisions with HTTP 200, two audio chunks and a terminal done event. Invalid streaming format, voice and speed requests return 400.

All 81 component combinations across nine formats and CPU/Auto/Vulkan were executed with the unchanged component gates. 29 pass, including all 27 F32/F16/BF16 combinations and the CPU/strict Vulkan Q4_K Talker runs. The 54 Vulkan/Auto component runs were repeated after SPIR-V optimization and every captured checkpoint and control output was bit-identical to the independently tested module. The device regression suite has 33 passing Sophon tests. The full library snapshot is 1,835 passed, 19 failed and 276 ignored, with the same 19 failed test names as its baseline. The existing ten clippy errors and 1,948 warnings remain unchanged in the modified Rust library scope.

Evidence is in [vulkan-repair-results.json](#2026-11-20-gpu-alignment-repair). It records source and binary identities, RED/GREEN regressions, component outcomes, optimized-module replay, HTTP entrypoints, shared regressions and remaining acceptance limits. The model remains Experimental because block formats, resident K-format decoder integration, the old remote Q6_K/F16-KV reference, full-duplex behavior and broader speech quality remain open.

## 2026-11-30 EPYC / RADV cross-validation

The Linux x86_64 test host uses an AMD EPYC 9334 and a RADV NAVI31 device with packed integer dot support and shaderFloat64. It downloaded 57 source files directly from ModelScope revision `990d6a74bbf15c1765a6f7736fa839f423fd5b59` and checked the size and SHA256 of all 40,332,620,227 bytes. The source model, GGUF exports and raw traces remained on the test host.

On the `653b2648e` build, nonstream speech for `你好。` with `brand_zh`, greedy sampling and seed 0 produced 17,280 samples in all three float formats. The unchanged waveform gate failed on RADV for F32 (rRMSE 0.066943), F16 (0.092104) and BF16 (0.010743). For F32, the sampled Talker IDs and Flow `mu`/`cond` matched. The rRMSE was `9.43e-6` at Flow velocity step 0, `1.38e-5` at HiFT F0 and `0.03032` at HiFT stage 1. The device waveform reached `0.06694`.

The Q6_K thinker with F16 KV matched all eight greedy IDs of the independent cached runtime-QDQ reference on CPU. Seven logit rows exceeded the original gate (maximum rRMSE 0.126883, minimum cosine 0.993686). This new run records the result for the replacement host. The interrupted run on the earlier host remains uncollected.

The EPYC cancellation fixture failed against the old F32 Vulkan projection with rRMSE 0.08704 and passed with the AVX-512 reduction. The F16 projection with F32 activations had a separate pre-fix cancellation failure with rRMSE 0.75 on the same host. The F32 dot and F16 F32-activation shaders now follow the two 16-lane CPU FMA streams for supported widths. The fixture uses a numerical tolerance.

On the `b267f4e0f` build, three Q8_0 strict Vulkan speech runs on RADV returned the same WAV SHA256. The CPU run timed out. The NVIDIA GB10 repeatability report remains open. The grouped Q8_0 shaders also had a weight-buffer read past the last aligned four-byte group. They now load the second word only for an unaligned group. The repeatability regression runs on fresh and reused projection runtimes with a 32 × 320 input and 1,024 outputs.

All five grouped-linear device checks pass on MoltenVK. The new cancellation check explicitly runs both 32-lane shader modes for width 48 and three output columns. This covers the half-vector tail and the partially filled last workgroup without relying on host AVX-512 support. The EPYC F16 dispatch and the repaired RADV waveform comparison still need results from the remote host.

## 2026-11-30 review fixes

The audio route fix in `22a0f9edc` attaches input routes to a thinker with a validated audio projector. The CPU HTTP probe used the Q4_0 thinker (`7149d9db…`), F32 audio, a 250 ms 440 Hz tone, four threads and context 128. The baseline server (`00780c34…`) returned 404 for audio chat and both JEV routes. The server with the route fix (`f7c230db…`) returned 200 for batch chat, chat SSE with a done event, single JEV and grouped JEV. Audio-only `output_audio: true` returned 400 and the vision-only configuration returned 404 on audio routes. Adding F16 Talker and code2wav produced HTTP 200 with a 17,280-sample WAV on `/v1/audio/speech`.

With glslang 16.2.0 and SPIRV-Tools 2026.1, restoring shader body comparison exposes the old `sophon_audio.spv` mismatch. The rebuilt module (`382e0cd1…`) passes the full `scripts/vulkan-shaders.sh check` with those versions. The M3 Max release-fast CLI (`ba21836b…`) runs all three short nonstream speech fixtures using the rebuilt shader. Against the retained CPU fixtures, rRMSE is `4.6249149e-5` for F32, `4.8784055e-5` for F16 and `5.6769100e-3` for BF16. All three pass the original rRMSE, cosine and max-absolute-error gates and match the earlier device waveforms numerically. The focused Rust checks passed 25 Sophon unit cases, 5 Sophon hardware cases and 5 grouped-linear device cases.

The separate M3 CPU Q4_0 thinker comparison used Transformers 4.57.6, the same GGUF, F32 KV and runtime QDQ. The greedy IDs match on all eight steps. Four logit rows fail the retained rRMSE limit of 0.03, with a maximum of 0.04382943 and a minimum cosine of 0.99906203. Replaying the head with Rust's exact input yields rRMSE below `1.535e-6` at every step. At the first attention norm, F32 rRMSE is `4.323e-8`. Five of 112,640 activation codes differ after Q8 rounding. At row 19, column 1913, the scaled values `63.499996` and `63.5` round to 63 and 64. The source of the earlier failed logit rows remains open.

On port 33138, 57 source files were downloaded to the remote host and verified. The remote Q4_0 thinker and lossless F32 vision projector match the local recorded GGUF hashes. SSH closed while Cargo was resolving dependencies. The runtime results for this host are pending.

### Q4_0 layer replay

On M3 Max, a trace-only build of `1fc6e065f` captured the 64 layer outputs during ordinary generation from the existing `7149d9db…` GGUF. Its prompt and greedy IDs match the original eight-step run. The original and instrumented attention-norm, final-norm, and logit values match across all 22 rows. A separate run with prefill batch size 1 also matches the batch-64 logits on all 22 rows.

At the first failed prediction (step 3, counting from 0), layer 0 Q and K projection rRMSE is below `1e-6`. The attention output entering the projection has rRMSE `1.397e-6`. One of its 8,192 Q8 activation codes differs after rounding, and the residual after the projection reaches `4.814e-5`. Before FFN down projection, 749 of 25,600 Q8 codes differ. At the end of layer 0 the residual rRMSE is `7.333e-4`, rising to `2.829e-2` after layer 63 and `3.689e-2` at the logits. Replaying the attention output projection, FFN gate/up and SiLU, and FFN down projection with the exact Rust input at each boundary gives a worst rRMSE of `3.100e-6` across the eight predictions. This localizes the first amplification to activation QDQ.

A diagnostic NEON build widened only the Q4_0 block sum to F64, with prefill batch size 1 to select the per-row kernel. Five logits rows exceeded the original gate, compared with four in the baseline. Its maximum rRMSE was `0.03767152`, and all eight greedy IDs still agreed. The F64 candidate was rejected.

The full-prefix oracle now decodes one module at a time. With `--reference-execution full-prefix --activation runtime --precision q4_0 --kv f32 --threads 4`, the real fixture used zero decoded-weight disk scratch and completed in 69.72 seconds on M3 Max with Transformers 4.57.6. It reproduced the eight greedy matches and all eight gate decisions. Four rows still exceed the 0.03 rRMSE gate, with a maximum of 0.04382943.

### F16 KV reference repair

The Rust F16 KV implementation rounds Q/K/V for its attention dot products and rounds the normalized probabilities before the value product. The previous Python cached reference rounded only K/V. Both Python execution modes now model all four rounding steps using independent PyTorch operations. The full-prefix mode retains the eager causal mask, the Rust teacher history and zero decoded-weight disk scratch.

The M3 Max CPU trace (CLI SHA256 `ba21836b356de592c1c29c16e65a66e347a5c6958991118ed05a95df30e732a0`) has 15 prompt tokens and eight prediction rows. The same Q4_0 GGUF (`7149d9db…`) was compared with `--kv f16 --reference-execution full-prefix --activation runtime --precision q4_0 --threads 4` in PyTorch 2.9.1 and Transformers 4.57.6. The reference used zero decoded-weight scratch bytes and took 80.38 seconds including layer decoding. All eight greedy IDs agree. Rows 3, 5, 6 and 7 (zero-based) exceed the original numerical gates, with maximum rRMSE 0.04961119 and minimum cosine 0.99882717. Q4_0 F16 KV remains a failed numerical comparison.

The replacement EPYC/RADV host verified the 57 source files and exported the Q4_0 thinker, F32 vision/audio and four speech formats. The Rust toolchain was installed from checksum-verified archives. SSH closed during the `540be8ca8` build, leaving the build and device results uncollected.

### Flow projections with packed weights and F32 activations

On M3 Max, the six block formats pass the conditioning checks with runtime QDQ and first exceed the original relative RMSE/cosine gate at `flow.velocity.0`. All four velocities and the final mel fail in each of the 12 baseline CPU/strict Vulkan runs. The F32-activation path keeps the existing packed GGUF weights and applies the shared weight-only projections on CPU and Vulkan. Flow uses this mode for its Euler solver.

| Flow GGUF format | Baseline CPU worst Flow rRMSE | CPU after fix | Auto after fix | Strict Vulkan after fix |
| --- | ---: | ---: | ---: | ---: |
| Q4_0 | 0.01746370 | 0.00056695 | 0.00056680 | 0.00056680 |
| Q4_1 | 0.02268873 | 0.00002682 | 0.00002965 | 0.00002965 |
| Q8_0 | 0.02419838 | 0.00002779 | 0.00002689 | 0.00002689 |
| Q4_K | 0.03494978 | 0.00003618 | 0.00003677 | 0.00003677 |
| Q5_K | 0.03407463 | 0.00007368 | 0.00007431 | 0.00007431 |
| Q6_K | 0.02307902 | 0.00002781 | 0.00003809 | 0.00003809 |

All 27 format/backend runs, including the nine F32/F16/BF16 controls, pass all 15 checkpoints against the same-GGUF pinned PyTorch reference. The Flow gate is rRMSE at most 0.001 and cosine at least 0.999999. The comparison uses four speech tokens, two prompt tokens, 12 Flow frames and a separate eight-frame HiFT input. Each Auto and strict Vulkan component run reports 639 device projections. [Binary, input and per-format timing evidence](#2026-12-01-packed-vulkan-flow-projections)

Standalone Q4_0 TTS with `你好。`, `brand_zh`, greedy sampling and seed 0 produces 18 speech tokens and 17,280 mono 24 kHz samples. For CPU, Auto and strict Vulkan, CLI and HTTP WAV/PCM agree within the waveform gate and SSE emits two audio chunks followed by a done event. In the connected waveform comparison against CPU, Auto and strict Vulkan both record rRMSE 0.01441872 and cosine 0.99989605, outside the original 0.01 and 0.9999 limits.

### Packed projection accumulation

On the Q4_0 connected fixture, replaying the device mel with the CPU excitation gives waveform rRMSE `2.19e-4`. Replaying the device excitation with the CPU mel gives `1.44e-2`. The F0 predictors agree with identical mel, and the excitation amplifies differences propagated through Flow. Replaying 636 packed projections with the same input gives a maximum CPU/device rRMSE of `6.38e-7`. Using host-style packed projection reductions on the device gives waveform rRMSE `4.42e-2`. A separate replay with CPU packed projections locates a remaining difference in the fourth Flow attention step.

Packed projections now retain small terms during reduction. The CPU uses independent F64 accumulators for F32 products and Vulkan compensates both the lane sums and the workgroup reduction. The 33-row cancellation fixture previously produced `0.25` in the affected row on both backends. Both now return `3.25` within the test tolerance.

On M3 Max the Q4_0 connected sample keeps the same 18 speech tokens across all three policies. Auto and strict Vulkan both reach rRMSE `5.66e-4` on the F32 waveform and `6.10e-4` on PCM16 against CPU, within the original `0.01` gate. CPU, Auto and strict Vulkan each pass CLI and HTTP WAV/PCM/SSE. Both GPU policies execute 639 device projections for the CLI sample. The same-host CLI measurements are 22.97, 18.23 and 24.51 seconds including load time.

The same 27 short component runs pass all 15 checkpoints under the independent PyTorch gates. The worst Flow rRMSE is `4.66e-4`. For the shared packed projection caller Aion, a real two-prediction fixture retains the same greedy IDs across the six block formats on CPU and Vulkan, with maximum before/after logit rRMSE `6.62e-7`. [Build hashes, entrypoints and numerical evidence](#2026-12-01-packed-vulkan-flow-projections)

On the preceding `d629ce8d4` build, all 18 block-format CLI and HTTP WAV/PCM/SSE combinations pass within their own backend. The cross-backend comparisons still differ in length for Q4_K Auto and exceed the waveform gate for Q5_K Auto and strict Vulkan.

### Thinker packed projections with F32 activations

For Q4_0 and F16 KV, retaining F32 activations only at the FFN down projection still leaves three of eight logit rows above the 0.03 rRMSE gate. Using F32 activations at all packed projections, including the vocabulary head, passes all eight rows against the independently decoded same-GGUF PyTorch reference. The pinned thinker opts into this mode in the shared CPU and resident Vulkan decoders. F16 weights still use their existing activation rounding.

| Policy on M3 Max | Logit rows passed | Greedy IDs matched | Worst rRMSE | Prefill seconds | Mean decode seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 8/8 | 8/8 | 0.00128966 | 33.39 | 3.342 |
| Auto with `RMI_GPU_PRECISION=fast` | 8/8 | 8/8 | 0.00077408 | 10.11 | 0.879 |
| Strict Vulkan | 8/8 | 8/8 | 0.00077408 | 11.11 | 0.872 |

Both device policies complete 14 submissions. The prompt has 15 tokens and the comparison includes seven teacher-forced decode rows. The PyTorch full-prefix run takes 62.80 seconds including GGUF layer decoding. The default Auto tier resolution still requires a device with the features of the selected Qwen3-VL tier.

CLI, HTTP batch and HTTP SSE return the same three-token answer on all three policies. CLI and HTTP JEV both select A, with a confidence difference of `4.95e-7` from CLI display rounding. The two device policies execute resident decode for both chat and JEV. [Per-step logits and entrypoint evidence](#numerical-evidence)

The real Qwen3-0.6B Q4_0 control keeps all 21 recorded CPU rows and the CLI answer on CPU and Vulkan. The focused Sophon, Qwen3 and Llama suites pass 26, 33 and 22 tests, respectively. The nine thinker reference tests pass.

The RADV host on port `31774` verified 57 ModelScope files and converted nine speech formats and the Q4_0 thinker. The SSH session closed during build preparation and subsequent connections were refused. Subsequent RADV runs are recorded below.

### 2026-12-01 Talker packed projections and connected speech

K-format Talker exports store the FFN down matrices in K blocks. Keeping their activations in F32 removes the Q8_K activation round trip on CPU and Vulkan. On the M3 Max fixture, Q4_K Auto had stopped at 16 speech tokens while CPU and strict Vulkan stopped at 17. All three policies now generate 18 speech tokens. Q5_K device waveform rRMSE dropped from 0.565228 to 0.001387, with identical speech IDs across the three policies.

The release-fast CLI ran `你好。` with `brand_zh`, greedy sampling, seed 0, four threads and a limit of 18 speech tokens. All 27 runs produced 17,280 samples at 24 kHz. Auto and strict Vulkan matched the corresponding CPU speech token sequence for all nine formats. Each device run passed the existing waveform gate of rRMSE <= 0.01, cosine >= 0.9999 and max absolute error <= 0.01.

| Format | Auto / Vulkan waveform rRMSE vs CPU | Worst Talker logits rRMSE across policies | Greedy steps matching the independent reference per policy |
| --- | ---: | ---: | ---: |
| F32 | 0.000002647 | 0.000003382 | 19/19 |
| F16 | 0.000003107 | 0.000006444 | 19/19 |
| BF16 | 0.005667932 | 0.000009525 | 19/19 |
| Q8_0 | 0.001040317 | 0.021227108 | 19/19 |
| Q4_0 | 0.000566060 | 0.024772631 | 19/19 |
| Q4_1 | 0.009583616 | 0.018328837 | 18/19 |
| Q4_K | 0.004087021 | 0.000015569 | 19/19 |
| Q5_K | 0.001386735 | 0.000009404 | 19/19 |
| Q6_K | 0.000535164 | 0.000004311 | 19/19 |

The initial independent same-GGUF Talker comparison used F32 activations for F32/F16/BF16 and K formats, and runtime activation QDQ for Q8_0/Q4_0/Q4_1. All 513 logit rows met the original numerical limits. At step 14 (zero-based), all Rust policies preferred token 4397 to 5123 by 0.007759, and the initial Q4_1 reference preferred 5123 by 0.014475. The logit rRMSE for that step was 0.010510. The combined numerical and greedy gate failed for Q4_1. An all-packed F32-activation candidate matched the corresponding F32-activation greedy reference for Q4_1 and exceeded the connected waveform gate (rRMSE 0.02978).

Q4_K, Q5_K and Q6_K pass all nine CLI/HTTP combinations. `POST /v1/audio/speech` returns matching nonstream WAV/PCM and two SSE audio chunks followed by a done event. Auto and strict Vulkan carry out 639 Flow/HiFT projections in each CLI run; the Talker carries out 48 and 1,920 device projections respectively. The model artifacts, binary SHA256s, elapsed times and per-policy metrics are in [precision-results.json](#2026-12-01-talker-packed-projections-and-connected-speech).

Self-review found that growing a weight-only prefill executor replaced an explicit Vulkan executor with CPU. The hardware test grows a 32-row executor to 33 rows and checks that it remains on Vulkan. It fails at that check before the fix and passes afterward. The M3 Max library suite repeats the baseline's 2,065 passes and the same nine failures. The new test is ignored by default and passed when explicitly selected.

The RADV build and the broader audio, multimodal and long-speech comparisons still have open validation rows. The 18-token fixture ends at its generation cap.

### 2026-12-01 Audio encoder and projector activations

The Sophon audio encoder and projector keep F32 activations for F16 and packed projections. Weight storage and the shared CPU/Vulkan kernels follow the GGUF format. A small activation next to a large one in the same Q8 block previously rounded to zero. The new audio projection test recovers the small contribution within its tolerance.

M3 Max runs use the same 20,480-sample, 16 kHz two-tone input and the same GGUF on both sides. The reference uses DuplexJev `b851ea57ba48b351bb9381d6c16d6d10619a9d6b`, PyTorch 2.9.1, four threads and F32 activations. All 27 format/policy runs pass the existing mel, encoder and projected-output thresholds. Each Auto and strict Vulkan run logs 246 device projections. The worst encoder rRMSE is 0.000268092 and the worst projected rRMSE is 0.000224661, both from Q8_0.

The original short CPU run measured projected rRMSE 0.015653 in F16, 0.030388 in Q4_1 and 0.067453 in Q4_K against their corresponding runtime-QDQ references. With F32 activations, the corresponding errors against the same-weight F32-activation references are 0.000014664, 0.000016807 and 0.000091484. The existing precision-specific gates remain the same. [Per-stage metrics, artifact hashes and timings](#2026-12-01-audio-encoder-and-projector-activations)

F16 and Q4_K also pass all 36 runs on both sides of the CNN, attention and processor boundaries. Each precision covers six input lengths and all three compute policies.

The real Q4_0 thinker with F16 KV and the Q4_K audio projector returns token 80443 on CPU, Auto and strict Vulkan. CLI, HTTP batch and HTTP SSE return the same text. HTTP also completes single and grouped audio JEV. Each policy's single-JEV probabilities match between CLI and HTTP exactly. The initial harness compared the whole result object and flagged differences in prefill timing and JSON display rounding. The recorded probabilities and tokens were checked from the same requests. Auto and strict Vulkan both execute the audio projections and the resident Thinker. Their single-JEV probability difference against CPU is 1.23354e-6, above the historical 1e-7 comparison. [Mixed-format outcomes](#2026-12-01-audio-encoder-and-projector-activations)

The focused Sophon suite passes 27 tests. The full library run adds one pass and repeats the same nine failures as the preceding head. The audio projection test fails before the change and passes afterward.

### 2026-12-01 Q4_0 Thinker F32 KV and image comparison

The `f0acdc126` CLI on M3 Max runs the fixed 15-token text prompt with F32 KV. CPU and Auto each pass eight independent same-GGUF comparisons, including all greedy IDs. Their worst logit rRMSE is `6.47392e-6` against the original limit of 0.03. The Auto log confirms CPU decode with F32 KV. Strict Vulkan reports that it requires F16 KV.

The same Q4_0 Thinker with F16 KV reads the lossless F32 vision projector. For the 32x32 red image, the standalone vision oracle matches all 32 checkpoints, with worst rRMSE `4.70055e-5`. Its independent projected image and three DeepStack planes feed the Thinker oracle. The official tokenizer's 82 prompt IDs match Rust exactly, including 64 image placeholders. Transformers supplies the three rotary axes and the reference causally evaluates the prompt and seven teacher tokens in one forward.

All eight image logit rows and greedy IDs pass on CPU, Auto and strict Vulkan. Worst rRMSE is `0.000530056` on CPU and `0.000688082` on both device policies, under the 0.03 gate. Auto explicitly selects the fast tier. The stock CLI with a full parity trace falls back on Auto and rejects that trace on strict Vulkan. For the numerical device runs, a temporary build leaves the resident prefill in its normal final-row mode and records its initial and seven decode logits. The two resident runs each log nine device decoder calls, including the two chunks covering the 82-token prefill. [Artifact IDs and per-step metrics](#numerical-evidence)

### 2026-12-01 Extended F32 Flow and HiFT replay

The original nonfinal and longer fixture inputs reproduce their recorded SHA256 values. The nonfinal fixture passes all 15 independent checks on CPU, Auto and strict Vulkan. The 64-frame Flow fixture with its separate 20-frame HiFT input still fails at `hift.stage.0`, with rRMSE `0.00130498` on CPU and `0.00130463` on both device policies against the original limit of `0.001`. Its remaining 14 comparisons pass on each policy, including waveform rRMSE of at most `0.004262` against the original `0.01` limit. [Original and current evidence](#2026-12-01-talker-packed-projections-and-connected-speech)

Feeding the Rust F0 values to the independent reference reduced stage 0 rRMSE to `1.77538e-6` on CPU. The released HiFT inference runs its F0 predictor in F64 and casts back to the mel dtype. Replaying the same Rust traces with `--hift-f0-precision f64` passes 15/15 checkpoints on each policy. Stage 0 rRMSE is at most `0.00038025` against `0.001`, and waveform rRMSE is at most `0.00124107` against `0.01`. The all-F32 F0 reference still reproduces the original failure. [F64 F0 results](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-01 RADV Q8_0 repeatability on port 32844

The EPYC 9334 / RADV NAVI31 host with Mesa 25.2.8 downloaded and checked the size and SHA256 of 57 ModelScope files (40,332,620,227 bytes). The source weights and GGUFs stayed on that host. The `4bb407da0` CLI runs `--tts --voice brand_zh --prompt '你好。' --max-tokens 18 --threads 4 --seed 0 --temperature 0` with the Q8_0 Talker and matching code2wav bundle.

CPU, Auto and both strict Vulkan repeats emit the same 18 speech token IDs and 17,280 samples. Auto and both strict Vulkan runs have identical WAV SHA256 and 824 Vulkan component calls per run. The device-to-CPU PCM rRMSE is `0.01042196` against `0.01`, cosine is `0.99994569` against `0.9999`, and max absolute error is `0.00314331` against `0.01`. The waveform gate fails on rRMSE. CLI wall times are 139.63 s on CPU, 71.19 s on Auto and 65.36/57.29 s on strict Vulkan, including startup. [RADV checks and binary hashes](#2026-11-20-gpu-alignment-repair)

Talker IDs, Flow `mu` and `cond` agree. Flow velocity step 0 rRMSE is `3.71e-6`, reaching `2.96e-5` at the mel output and `2.07e-4` at HiFT F0. Running the independent F64 F0 predictor on each input mel leaves the F0 difference at `2.06e-4`. Each Rust F0 is within `4.51e-7` rRMSE of the reference on the same mel. The mel difference propagates through F0 and the waveform. SSH closed before the subsequent F32 waveform comparison and Thinker results could be collected. [Stage metrics](#2026-11-20-gpu-alignment-repair)

### 2026-12-01 Image chat template and HTTP preflight

The fixed RGB image with Q4_0 Thinker, F16 KV and the lossless F32 projector previously produced 82 CLI prefill tokens and 86 HTTP prefill tokens. HTTP had taken the handwritten ChatML image path with its think suffix. The fix renders the checkpoint Jinja template for Sophon image requests and expands the image markers at their rendered positions. On CPU, the real CLI and HTTP traces contain the same 82 prompt IDs as the independent Transformers reference. HTTP rejects the expanded 257-token request before SSE when context is 256.

On M3 Max, CPU, Auto and strict Vulkan all return `A solid,` from the CLI, HTTP batch and HTTP SSE. Single and grouped image JEV select Red, with zero CLI-to-HTTP probability difference within each compute policy. The Auto test selects the fast precision tier. Compute traces confirm resident decoder execution for both device policies. The two regression checks reproduce the original failure and pass after the fix. The full library run has 2,066 passes and the same nine failures as its baseline. [Entrypoint evidence](#coverage-matrix)

### 2026-12-01 Q4_0 F32 KV text HTTP and JEV

With the same Q4_0 GGUF and F32 KV fixture, HTTP batch and SSE each match the independent reference's 15 prompt IDs and eight greedy IDs. All eight logit rows per request pass on CPU and Auto. The worst rRMSE is `6.47392e-6` against `0.03`. Auto generates on CPU. CLI and HTTP single and grouped JEV select Paris with zero probability difference within each policy. Strict Vulkan server startup rejects F32 KV and reports the F16 requirement. [Text entrypoints](#coverage-matrix)

### 2026-12-01 Q4_1 Talker Q8_1 block sums

The Q4_1 Talker reference now uses Q8_1's separately rounded block sum in the GGUF minimum term, including the speech head. The original QDQ-only reference used the reconstructed Q8_0 sum. Replaying the same traces on CPU, Auto and strict Vulkan, the corrected reference selects Rust's token 4397 at step 14 and passes 19/19 numerical logits per policy with a worst rRMSE of `0.0226715` against `0.03`. The corrected run matches 18/19 greedy IDs per policy. At step 12 (zero-based), Rust selects 4400 and the reference selects 4481 with a margin of `0.011103`. That build failed the combined gate. [Q4_1 Talker replay](#2026-12-01-talker-packed-projections-and-connected-speech)

On the Q8_1-activation CPU build, reusing the Rust hidden state at step 12 in the independent Q4_1 head gives logits rRMSE `1.08502e-7`. Both heads select 4400 on that input. The final hidden states from the independent forwards differ by rRMSE `0.0260565`. At step 0, first-layer attention rRMSE of `1.33229e-5` changes two Q8 activation codes entering the output projection across the eight prefill rows. Reusing the Rust attention output in that projection reduces the first-layer FFN output rRMSE from `0.000973756` to `8.05270e-7`. This replay isolates one quantization-sensitive boundary upstream of the output head. [Same-input comparisons](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-01 Q4_0 image CLI context and F32 KV

The old image CLI dispatched an 82-token resident Vulkan prefill with `--kv-cache f32 --max-context 32`. The CLI now runs Sophon image requests through the same runtime as HTTP. On M3 Max the 82-token prompt plus three requested tokens is rejected at context 32. A custom template without an image marker also fails. The CLI and server both reject strict Vulkan with F32 KV. With F16 KV the strict Vulkan CLI returns `A solid,` and records four resident decoder calls.

With F32 KV, Q4_0 Thinker and the lossless F32 projector, CPU and Auto both decode on CPU. The CLI and HTTP batch requests match all 82 prompt IDs from Transformers, generate `[32, 6437, 11]` and have zero CLI-to-HTTP difference on all three logit rows. The independent F32-KV reference matches all three greedy IDs and passes the original logit gates, with worst rRMSE `2.55993e-5`. HTTP SSE produces the same text and rejects an expanded 257-token request with 400 at context 256. Single and grouped image JEV select Red with exact CLI-to-HTTP probabilities within each policy. The Vulkan-feature library run repeats the baseline's 2,066 passes, nine failures and 307 ignored tests. [Image entrypoint results](#coverage-matrix)

### 2026-12-01 Q4_1 Talker and connected waveform retest

Q4_1 Talker keeps its packed weights and uses F32 activations. The first F32-activation build matched the greedy reference and still exceeded the connected waveform rRMSE limit. At zero-based Flow step 2, block 1, replaying identical Q, K and V produced two different attention output values. For query 387, head 1 and key 291, `exp(-1.0149801969528198)` rounded to `0.3624096214771271` on CPU and `0.3624095916748047` in the device shader. HiFT amplified the Flow difference. The Sophon shader now includes the degree-12 term in the existing exponential approximation. The shader check confirms that the other SPIR-V modules retain their original hashes.

On M3 Max / MoltenVK, CPU, Auto and strict Vulkan each pass all 19 logits and greedy IDs against the independent same-GGUF F32-activation reference. Worst logit rRMSE is `3.01634e-6` against `0.03`. The release-fast CLI, HTTP WAV/PCM and HTTP SSE runs use `你好。`, `brand_zh`, seed 0, greedy, four threads and an 18-speech-token limit. They produce 17,280 samples at 24 kHz. Device-to-CPU rRMSE is `4.17585e-4` for the F32 waveform, `4.49514e-4` for batch PCM16 and `3.97963e-4` for streamed PCM16. All pass the original waveform gate (`0.01` rRMSE, `0.9999` cosine and `0.01` maximum absolute error). The independent reference covers Talker logits and the waveform comparison uses the Rust CPU output.

Auto and strict Vulkan each log 639 Flow/HiFT device projections per CLI run. Their Talker logs record 48 and 1,920 device projections respectively, with attention and F32 KV on CPU. CLI wall times including startup are 30.19 s on CPU, 33.03 s on Auto and 33.85 s on strict Vulkan.

All 135 checks across nine strict Vulkan short Flow/HiFT fixtures pass. The exponential midpoint regression passes on hardware. The library suite has 2,066 passes, the same nine baseline failures and 308 ignored tests. This build preceded the RADV retest below. [Per-policy results and build hashes](#2026-12-01-talker-packed-projections-and-connected-speech)

The same build also runs `你好，欢迎使用语音助手。[breath]` on CPU and strict Vulkan with the same voice, seed and four threads. Both retain all 123 logit and greedy matches to their independent F32-activation reference, with worst logit rRMSE `6.76785e-6`. The 115,200-sample device waveform passes the original gate at rRMSE `0.00488538`. Both paths and the reference repeat speech ID 274 over the final 52 steps. The CLI reaches the 120-speech-token cap before EOS. This fixture passes the numerical checks and leaves natural termination open. [Tagged fixture results](#2026-12-01-talker-packed-projections-and-connected-speech)

The first Q4_1 commit failed the CI shader rebuild check. SPIRV-Tools 2026.1 emits two unsigned integer additions where the local 2026.3 build uses selects with the same results. Rebuilding `sophon_audio.spv` with CI's glslang 16.2.0 and SPIRV-Tools 2026.1 passes the full local shader check. The rebuilt Auto and strict Vulkan binaries each pass all 19 independent logit and greedy checks and the CLI/HTTP WAV, PCM and SSE checks. The measured waveform errors match the preceding short fixture. The midpoint hardware regression passes again and the full library suite retains the same nine failures. [Initial CI failure](https://github.com/Liyulingyue/rust-model-inference/actions/runs/46507482379/job/142161533423) / [Rebuild hashes and results](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-01 Q4_0 serial speech entrypoints

The CLI and server shared an early validation rule that rejected `--voice` when paired with `--tts-model`. The existing voice rule now runs at that earlier point. A regression covers both entrypoints with matching Thinker, audio, Talker and code2wav arguments. It reproduces the old rejection and passes with the fix. The library suite has 2,067 passes, the same nine failures and 308 ignored tests.

The first CLI fix changed the diagnostic that the PiVo integration test expects for speech controls outside TTS. The follow-up restores that diagnostic and passes both PiVo CLI tests and both speech postprocessor tests. [Initial x86 CI failure](https://github.com/Liyulingyue/rust-model-inference/actions/runs/46516704092/job/142194129991)

The M3 Max fixture uses Q4_0 components, an F32 HiFT payload and F16 Thinker KV. A 20,480-sample, 16 kHz synthetic two-tone WAV with `请简短回答。`, `brand_zh`, four threads, greedy sampling and seed 0 returns `((noise))`, 13 speech tokens and 12,480 samples on CPU, Auto and strict Vulkan. CLI and HTTP batch agree within each policy. Each HTTP SSE request emits three text deltas, two PCM16 chunks and a done event with the same text IDs and sample count as batch. The two device policies pass the original waveform gate with PCM16 rRMSE `5.22496e-5` for batch and `0.00379835` for SSE against CPU. Auto selects the fast tier. Both log one device audio frontend call, four resident Thinker calls and device Talker and HiFT work per CLI request. CLI wall times including startup are 79.16 s on CPU, 34.22 s on Auto and 43.27 s on strict Vulkan. [Entrypoint results and hashes](#coverage-matrix)

The separate Q4_0 Talker comparison for that transcript matches all 15 greedy IDs. Four logits rows exceed the original rRMSE limit of `0.03`, with worst rRMSE `0.0460489`. Replaying the first layer with the Rust attention output identifies five changed Q8 activation codes across the eight prefill rows. At prediction step 1, using that input in the independent forward reduces the final hidden-state rRMSE from `0.047927` to `0.037677`. The same-input speech head has rRMSE below `1e-7` at that step.

An F32-activation trial passes all 13 same-file Talker steps for the serial fixture and all 19 steps per policy for standalone `你好。`. It changes the serial speech sequence to 11 speech tokens and raises batch PCM16 rRMSE to `0.055104` on both device policies. The standalone trial also exceeds the SSE waveform limit at rRMSE `0.014242`. Its second chunk first differs at Flow velocity step 1, grows to mel rRMSE `3.48416e-6` and then reaches HiFT F0 rRMSE `1.71528e-5`. Replaying the identical final spectrum gives device iSTFT rRMSE `1.20524e-6`. The voice fix is verified with Q8_0 Talker activations. [Activation trial and stream traces](#coverage-matrix)

For the failed nonstream F32-activation trial, HiFT reruns on identical mel and excitation at rRMSE `3.24286e-6`. The Flow velocities agree through the first two Euler updates. During the third update, the FFN down projection in block 6 (zero-based) receives identical `[442, 2048]` inputs. It differs at one output, frame 333 and channel 540, by `2.38419e-7`. The independent F64 sum of the rounded products lies `3.10862e-15` below the F32 rounding midpoint. The CPU rounds down and the device rounds up. The following block receives a different residual. [Same-input projection replay](#coverage-matrix)

### 2026-12-01 Packed Vulkan Flow projections

Flow requests the extended accumulator through its packed projection path. The shader retains the rounding residual from the lower sum and combines the residuals before rounding to F32. Self-review found that the first version dropped the lower residual after cancellation. On MoltenVK, this produced `5.96046e-8` instead of `8.94070e-8` in the synthetic Q4_0 projection. The regression also covers a sum just beyond an F32 midpoint and residuals with opposite signs. The final shader passes all three cases and rebuilds with CI's glslang 16.2.0 and SPIRV-Tools 2026.1.

The initial CI test used the production session constructor, which rejected Lavapipe as a software device before the test reached the shader. The regression now constructs its Vulkan context directly and uses the same Flow projection. [Initial CI failure](https://github.com/Liyulingyue/rust-model-inference/actions/runs/46526111360/job/142227456578)

The full Vulkan-feature library suite has 2,067 passes, the same nine failures as `0768d1ba9` and 309 ignored tests. The standard grouped packed projection and shader index checks pass, and the standard packed projection SPIR-V retains its existing hash. Qwen3-0.6B Q4_K_M returns the same eight-token greedy text and records eight resident Vulkan calls on each build. All nine strict Vulkan short Flow/HiFT fixtures pass 15/15 checks on M3 Max. The worst rRMSE across the 135 checks is `4.65279e-4`. [Component and regression results](#2026-12-01-talker-packed-projections-and-connected-speech)

Q4_0 Talker now uses F32 activations with its packed weights. Q4_0 and Q4_1 each pass 19/19 independent same-GGUF logit and greedy checks per policy for `你好。`. Worst logit rRMSE is `6.64655e-6` for Q4_0 and `3.01634e-6` for Q4_1, against `0.03`. CLI and HTTP WAV, PCM and SSE pass on CPU, Auto and strict Vulkan. The highest device-to-CPU PCM16 rRMSE over batch and SSE is `4.56538e-5`, against `0.01`. [Short TTS results](#2026-12-01-talker-packed-projections-and-connected-speech)

The Q4_1 `[breath]` CLI retest on the same build matches all 123 sampled IDs between CPU and strict Vulkan and returns 115,200 samples. The device F32 waveform rRMSE is `2.28600e-6` against CPU. The run still reaches the 120-speech-token cap. [Tagged fixture and earlier results](#2026-12-01-talker-packed-projections-and-connected-speech)

For the Q4_0 serial speech fixture above, each policy returns the same three text IDs, 11 speech tokens and 10,560 samples via CLI and HTTP batch/SSE. CPU Talker passes all 13 independent reference rows, with worst logit rRMSE `9.20267e-6`. The older Q8-activation build exceeded the `0.03` limit on four rows. Auto and strict Vulkan execute the frontend, resident Thinker and mixed speech kernels. The device PCM16 rRMSE against CPU is `4.42523e-5` for batch and `3.14232e-5` for SSE. [Serial speech results](#coverage-matrix)

The final build was replayed on M3 Max using existing GGUF files. Port 32844 closed during the SSH handshake. Its Q8_0 waveform exceeded the `0.01` gate at rRMSE `0.01042196`. [Earlier RADV measurements](#2026-11-20-gpu-alignment-repair)

### 2026-12-01 RADV speech on port 32519

The EPYC 9334 and RADV NAVI31 host with Mesa 25.2.8 downloaded the pinned ModelScope revision directly and verified the size and SHA256 of all 57 files, totalling 40,332,620,227 bytes. It ran the merged `511e6d6fb` build. The Q8_0 fixture returned 17,280 samples in each policy. Its CPU WAV hash matched the earlier host. Auto and two strict Vulkan runs returned the same WAV, with rRMSE `0.00642826`, cosine `0.99997934` and max absolute error `0.00204468` against CPU. All three meet the original gates. Q8_0 HTTP WAV, PCM and SSE on CPU also pass. [RADV receipts](#2026-11-20-gpu-alignment-repair)

The F32 CLI produces the same Talker IDs across the three policies. Its device waveform rRMSE is `0.375656` against the `0.01` gate. The first captured Flow velocity differs by rRMSE `6.41299e-6`, and mel by `2.73499e-5`. HiFT replay on identical mel and excitation gives `4.06261e-6` waveform rRMSE, and replay on identical spectrum gives `9.52671e-7`.

The existing attention midpoint test reproduced on RADV with rRMSE `0.295301`. A reduced Vulkan shader evaluates `exp(-1.0149801969528198)` as `0.3624095916748047`. The last fused range-reduction operation drops the low ln(2) correction. Keeping the multiply and subtract separate in the higher-order Sophon shader gives `0.3624096214771271`, the F64 reference rounded to F32, and restores the expected attention value in that probe. The updated shader rebuilds with the CI toolchain. Port 32519 returned `Connection refused` before the full speech replay on the corrected RADV shader and the Thinker results could be collected. [Numerical and build details](#2026-11-20-gpu-alignment-repair)

The corrected shader passes six targeted tests on MoltenVK. The F32 and Q4_1 short CLI cases each match all 19 Talker IDs across CPU and strict Vulkan. PCM16 rRMSE is `4.62491e-5` for F32 and `3.11046e-5` for Q4_1. The library suite has 2,071 passes and the same nine failed names as the previous branch. [Local results](#2026-11-20-gpu-alignment-repair)

### 2026-12-01 Corrected RADV speech on port 35709

An EPYC 9334 with RADV NAVI31 and Mesa 25.2.8 runs commit `2ac7b6276`. Linux downloads and verifies the same 57 pinned ModelScope files (40,332,620,227 bytes). F32 and Q8_0 retain their respective CPU WAV hashes from port 32519. The corrected shader passes all three RADV regression tests for the attention midpoint, packed projection and chunk attention.

The CLI and HTTP WAV, PCM and SSE runs use `你好。`, `brand_zh`, seed 0, greedy, four threads and an 18-speech-token limit. Each returns 17,280 samples at 24 kHz. Auto and strict Vulkan record 824 device component calls per CLI run. Each HTTP device policy records 2,556 Vulkan projections across three requests. All requests return 200, and each SSE response includes two audio chunks and a completion event. Within each policy the CLI WAV and HTTP batch WAV/PCM have zero PCM16 error.

| Format | CPU/device CLI and HTTP batch PCM16 rRMSE | CPU/device HTTP SSE PCM16 rRMSE | Worst independent Talker logit rRMSE |
| --- | ---: | ---: | ---: |
| F32 | `5.24659e-5` | `6.13514e-5` | `1.87097e-6` |
| Q8_0 | `3.58276e-5` | `4.37245e-5` | `0.0190703` |

Both formats pass the original waveform gates (rRMSE ≤ 0.01, cosine ≥ 0.9999, max absolute error ≤ 0.01). The first HTTP WAV request passes 19/19 same-GGUF Talker logit and greedy comparisons per format and compute policy against the independent decoder. The CLI paths retain the same Talker IDs across the three policies. F32 CLI wall time is 37.659 s on CPU, 14.306 s on Auto and 19.084 s on strict Vulkan. Q8_0 takes 39.806 s, 12.135 s and 12.491 s respectively, with a 12.355 s strict repeat. Wall time includes startup on the shared host. [Build hashes and results](#2026-11-20-gpu-alignment-repair)

The later `8b9838e57` CLI also passes both strict Vulkan TTS replays using the earlier CPU waveform as reference. F32 and Q8_0 PCM16 rRMSE remain `5.24659e-5` and `3.58276e-5`.

On M3 Max the same source passes F32 CPU, Auto and strict Vulkan CLI and HTTP WAV, PCM and SSE. The device-to-CPU PCM16 rRMSE is `4.62491e-5` for batch and `6.13525e-5` for SSE. All three first WAV requests pass 19/19 independent Talker logits and greedy IDs, with worst rRMSE `3.38198e-6`.

### 2026-12-01 RADV packed Thinker submissions

Port 35709 runs an EPYC 9334 with RADV NAVI31 and Mesa 25.2.8. The earlier `2ac7b6276` Q8_0 resident run reports completion of the first Vulkan submission and returns an all-zero logit row. The next device submission reports `VK_ERROR_DEVICE_LOST`. The Q4_0 image CLI reproduces device loss with prefill batch sizes 16 and 64. Auto replays the image request on CPU.

The `8b9838e57` build submits the packed weight-only decoder in groups of eight layers and keeps the token commit at the end of the full input. On the same Q8_0 GGUF with F16 KV, Auto and strict Vulkan each run eight resident decoder calls for the fixed 15-token text prompt and seven continuation inputs. Each passes eight independent same-GGUF logit and greedy comparisons. Worst logit rRMSE is `0.000947455`, below `0.03`. The CPU reference passes with worst rRMSE `0.000905439`. Q4_K also passes all eight independent checks per policy. Worst rRMSE is `0.00134714` on CPU and `0.00204086` on each device policy against `0.03`. Each device run records eight resident decoder calls. The Q4_K CLI, HTTP batch/SSE and single/grouped JEV pass on all three policies. Within each policy both JEV probability differences are zero. The absolute device-to-CPU differences are at most `1.130e-8` for single and `1.192e-7` for grouped. Q6_K passes all eight independent checks on CPU, Auto and strict Vulkan after retrying the CPU reference with a longer deadline. The unchanged gate is `0.03`. Worst rRMSE is `0.00113084` on CPU and `0.00133014` on the device policies, with eight resident decoder calls per run.

Q4_0 with the lossless F32 vision component returns `A solid,` for the fixed red square. CPU, Auto and strict Vulkan pass public CLI, HTTP batch and SSE, expanded-context rejection and single/grouped image JEV. Both JEV modes select Red and each policy has zero CLI-to-HTTP probability difference. The first strict HTTP attempt exceeds the harness startup deadline. The successful retry uses an extended startup window. Auto and strict Vulkan each log 14 resident decoder calls across the HTTP requests. The Q8_0 text fixture passes CLI and HTTP batch/SSE on CPU, Auto and strict Vulkan. The strict HTTP process starts after the shorter initial harness deadline. All three policies choose Paris in single and grouped text JEV with zero CLI-to-HTTP probability difference. Device-to-CPU probability differences are at most `2.573e-8` for single and `1.374e-8` for grouped.

The Q6_K short text fixture passes CLI, HTTP batch and SSE, and both text JEV routes on all three policies. Both JEV modes select Paris and the CLI-to-HTTP probability difference is zero within each policy. The largest device-to-CPU differences are `8.286e-10` for single JEV and `7.732e-9` for grouped JEV. For Q4_K and Q6_K, Auto and strict Vulkan each log eight resident decoder calls in CLI chat, two per CLI JEV route, 16 across HTTP chat and four across HTTP JEV. The Q6_K CLI reports 529.529 s on CPU, 5.763 s on Auto and 5.792 s on strict Vulkan for prefill and generation. The independent PyTorch full-prefix forward on the same shared host takes 397.745 s. The device probe wall times including startup are 41.440 s and 50.944 s. [Timing and scope](performance.json)

The Q5_K GGUF is 22,543,604,864 bytes. All three policies pass eight same-GGUF logit and greedy comparisons with worst rRMSE `0.000830305` on CPU and `0.000995606` on both device policies, against `0.03`. CLI and HTTP batch and SSE return the same chat text. Single and grouped JEV select Paris with zero CLI-to-HTTP probability difference within each policy. Device-to-CPU differences are at most `1.192e-7` for single and `8.459e-11` for grouped. The first strict grouped CLI loses its RADV context after the 64-row prefill chunk. Both isolated repeats with the same binary and arguments complete the five-row continuation on Vulkan and agree with HTTP probabilities. The initial failure and both successful repeats are recorded together.

The Q5_K CLI reports prefill and generation times of 69.697 s on CPU, 7.096 s on Auto and 9.055 s on strict Vulkan. The independent PyTorch full-prefix forward takes 179.573 s on the same shared host. [Timings and artifact hashes](performance.json)

The small GPU regression runs a prefill and decode across a layer submission boundary. It fails with one submission before the change and passes with two after it. The new M3 Max library suite has 2,071 passes and the same nine failed test names as the preceding build. On RADV, the Qwen3-0.6B Q4_0 control emits the same eight tokens with 14 resident calls on upstream `8ece3c699`, the previous Sophon build and the corrected build. Two Q4_0 F16-KV text trials on M3 Max retain the same eight-token output and eight resident calls per trial. Prefill and generation take 14.12–15.40 s before batching and 13.86–13.99 s after batching. [Build and parity results](#numerical-evidence) / [Paired M3 Max runs](performance.json)

### 2026-12-01 Same-GGUF Q4_0 audio-to-Thinker reference

The M3 Max build `6cdb8db9` uses the existing Q4_0 thinker and Q4_0 audio encoder/projector. The fixture is the F32 CPU `你好。` voice replay resampled to 11,520 mono PCM16 samples at 16 kHz. The CLI prompt is `请转录这段语音。` with four threads, greedy decoding and F16 KV. The pinned DuplexJev audio reference passes the mel, encoder and projection gates. The five projected rows have rRMSE `3.58382e-6`.

The independent projection feeds Transformers 4.57.6 with the same dequantized thinker and linear audio positions. All 20 prompt IDs agree. The CPU runtime and reference choose token 111308 (`您好`) and then stop token 151645. Both logits rows pass the fixed Q4_0 gate. The maximum rRMSE is `1.14230e-4` against `0.03` and the minimum cosine is `0.9999999948` against `0.999`. The 21-position full-prefix reference forward takes 107.111 s and 61.615 s on replay with identical metrics. The oracle verifies the projection and trace hashes and counts the final stop prediction among the comparisons. Empty traces and traces with insufficient prediction rows fail before the model forward.

The scorer re-prefills each of the same two prefixes. Both greedy IDs match the reference on every policy, including explicit `RMI_GPU_PRECISION=fast` with Auto. The table reports the sum of the two scorer calls, including audio encoding. The PyTorch timing above starts after audio projection and computes both rows in one forward.

| Policy | Actual Thinker | Vulkan audio projection calls | Worst logit rRMSE | Scorer wall time |
| --- | --- | ---: | ---: | ---: |
| CPU | CPU | 0 | `1.14230e-4` | 39.360 s |
| Auto | CPU | 178 | `2.38040e-4` | 41.390 s |
| Vulkan | Resident Vulkan | 178 | `3.29616e-4` | 58.230 s |
| Auto with fast tier (scorer only) | Resident Vulkan | 178 | `3.29616e-4` | 45.516 s |

CPU, default Auto and strict Vulkan also pass CLI audio chat, HTTP batch and SSE, and single and `block_choice` grouped audio JEV. Strict Vulkan HTTP records 8 resident decoder calls and 534 audio projection calls. Default Auto leaves the Thinker on CPU because MoltenVK lacks `shaderFloat64`. Within each policy, the CLI and HTTP JEV probabilities agree exactly. Across policies, the largest differences against CPU are `1.84507e-6` for single JEV and `2.72295e-7` for grouped JEV, both above the historical `1e-7` comparison. The choices agree in both modes. [Entrypoint receipts](#coverage-matrix) / [Timings](performance.json)

### 2026-12-01 F32-KV audio and incremental Vulkan decode

The M3 Max build at `9a31e99d` also passes the matching Q4_0 audio and Thinker fixture with CPU/F32 KV. The 20 prompt IDs, token 111308 and stop 151645 match the independent reference. Both logits rows pass with worst rRMSE `2.89801e-6` against `0.03`. CLI, HTTP batch and HTTP SSE return the same text and emitted token. [F32-KV results](#coverage-matrix) / [Timings](performance.json)

With strict Vulkan and F16 KV, `RMI_MODEL_CONTRACT=1` compares the resident prefill and 16 incremental steps to CPU using the same projected audio. The worst relative L2 is `2.21715e-3` for logits and `1.74525e-3` for KV against `0.05`. Both paths choose the same greedy IDs during the probe. The probe restores the prompt and generation returns `您好`. The log records 19 resident calls, including the probe and prompt replay. [Resident decode results](#coverage-matrix)

### 2026-12-01 F32 speech across Darwin and an x86-64 Linux container

Two builds at `9a31e99d` use the same F32 GGUFs and the fixed `你好。` fixture. The 19 sampled Talker IDs agree and both waveforms contain 17,280 samples. The waveforms differ by rRMSE `0.288202` against `0.01`. Flow `mu`, `cond` and speaker conditioning agree. The first captured difference is Flow `velocity.0` at rRMSE `1.78402e-5`. Mel rRMSE is `8.74007e-6` and the HiFT excitation input differs by `0.00254494`.

The pinned HiFT reference matches each runtime once given its exact mel and excitation, with worst waveform rRMSE `1.17809e-5`. It matches the 246 standalone F32 HiFT tensor payloads to the bundled weights. Swapping only the excitation reproduces rRMSE `0.288316` on the reference. Swapping only the mel gives `0.000625`. The cross-architecture waveform gate remains failed. [Stage comparisons and reference replay](#2026-12-01-talker-packed-projections-and-connected-speech)

The same x86-64 executable on the native EPYC 9334 host at port 36206 matches all 19 Talker IDs. Compared with M3 Max, the PCM waveform has rRMSE `0.123483` against `0.01`. The Flow mel and HiFT F0 have rRMSE `7.556e-6` and `9.738e-6`. Same-input HiFT waveform replay passes on each host with worst rRMSE `2.847e-5`. Swapping the excitation alone gives `0.123599`, while swapping the mel alone gives `0.0005481`. Disabling SIMD on both hosts leaves waveform rRMSE `0.103356`. A wrapped F64 phase trial on the captured inputs gives `0.119301` on the native pair and `0.103067` on the scalar pair. The phase trial stays out of the runtime. [Native comparison and phase trial](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-01 Native RADV verification on port 36206

The EPYC 9334 and RADV NAVI31 host with Mesa 25.2.8 downloads and checks the size and SHA256 of all 57 pinned ModelScope files (40,332,620,227 bytes) directly. The CLI, server and logits probe are streamed as a 33 MiB archive of build `9a31e99d`. The host confirms the archive, source pin and executable hashes before running inference.

F32 and Q8_0 short speech pass the native CLI waveform gate on Auto and strict Vulkan with maximum PCM16 rRMSE `5.24659e-5` and `3.58276e-5` respectively against `0.01`. Each device run records 824 component calls and retains the CPU sampled Talker IDs. Both strict Q8_0 runs and the Auto run produce the same WAV SHA256. The F32 CPU WAV also reproduces the earlier native `35709` hash. All six format and policy combinations pass HTTP WAV, PCM and SSE. Each passes 19 independent Talker logits and greedy checks, with worst rRMSE `1.87097e-6` for F32 and `0.0190703` for Q8_0 against their original `0.001` and `0.03` gates.

The Q4_1 Thinker with F16 KV passes eight same-GGUF logits and greedy checks per policy. Worst rRMSE is `0.00109770` on CPU and `0.000741423` on both Auto and strict Vulkan against `0.03`. Auto and strict Vulkan each record eight resident calls in the numerical probe. The independent reference forward takes 141.168 s on this host. [Artifact identities and comparisons](#2026-11-20-gpu-alignment-repair) / [Timings](performance.json)

Q4_1 CLI, HTTP batch and SSE return the same eight-token response on CPU, Auto and strict Vulkan. All three CPU entrypoints match the independent eight-row comparison. Single and grouped text JEV have zero CLI-to-HTTP probability differences within each policy. Auto and strict Vulkan each record 16 HTTP resident decoder calls. [Text entrypoint results](#coverage-matrix)

The Q4_0 red image with the lossless F32 projector and F16 KV passes strict Vulkan CLI, HTTP batch and SSE. The text is `A solid,`, and the oversized context request returns HTTP 400. Single and grouped image JEV both select Red with zero CLI-to-HTTP probability difference. The server records 14 resident decoder calls. [Image entrypoint results](#coverage-matrix)

### 2026-12-01 RADV audio understanding with matching Thinker weights

The legacy Q8_0 audio export exceeds the sampled rRMSE budget at `audio_tower.layers.0.fc2.weight` (0.0105698 against 0.01). The updated export retains that 896 × 3584 matrix in its source BF16. Its 110 Q8_0, 190 F32 and one BF16 tensors pass the independent verifier with worst sampled tensor rRMSE `0.00974449`. The same verifier still detects the legacy file's numerical failure. All 74 converter and Oracle tests pass with the pinned references available. [Export results](#2026-12-01-audio-encoder-and-projector-activations)

The same host runs the 11,520-sample clip on Q4_0 and the updated Q8_0 audio export, each paired with the matching Thinker and F16 KV. Both CPU runs pass the independent mel, audio encoder and projection checks. The 20 prompt IDs and both prediction IDs, including the stop, agree with the same-GGUF Thinker reference under each policy.

| Weights | Greedy IDs | CPU logits rRMSE | Auto and strict Vulkan logits rRMSE | Limit |
| --- | --- | ---: | ---: | ---: |
| Q4_0 | 111308, 151645 | `4.004e-4` | `2.921e-4` | `0.03` |
| Q8_0 | 108386, 151645 | `2.694e-4` | `1.830e-4` | `0.03` |

Each device logits probe records two resident Thinker calls and 178 Vulkan audio projections. CLI and HTTP batch/SSE emit the same token for each format. Single and grouped audio JEV select A on all three policies with zero CLI-to-HTTP probability differences within each policy. The maximum CPU-to-device probability differences are `1.192e-6` for Q4_0 and `9.537e-7` for Q8_0, above the historical comparison limit of `1e-7`. The independent full-prefix forward takes 169.311 s for Q4_0 and 125.779 s for Q8_0. [Entrypoint results](#coverage-matrix) / [Same-host timings](performance.json)

With the Q8_0 Talker and bundled Flow/HiFT, serial speech-to-speech returns `你好`, 17 speech tokens and 16,320 samples through CLI, HTTP WAV and PCM SSE on CPU, Auto and strict Vulkan. Device-to-CPU PCM16 rRMSE is `3.959e-5` for batch and `3.370e-5` for SSE against `0.01`. All 19 CPU Talker logit rows pass the `0.03` limit, with worst rRMSE `0.0132201` against the runtime-activation reference. Its masked-greedy check differs at step 12. Rust chooses 4427 with a 0.034004 advantage over 5153, while the reference chooses 5153 with a margin of 0.009851. Independent replays with runtime and F32 reference activations reproduce the step-12 difference, and the Rust CLI and first HTTP request agree. [Serial speech and Talker results](#coverage-matrix)

A standalone Talker replay for the same text reproduces the 19 sampled IDs. At step 12 the final normalized hidden state differs by rRMSE `0.016528`. Replaying the output head with Rust's hidden state gives rRMSE `1.539e-7` and the same scores for the two candidates. [Checkpoint replay](#coverage-matrix)

### 2026-12-01 RADV image and audio in one Thinker request

The pinned DuplexJev vision model applies three-axis M-RoPE to image grids and linear text positions to audio. The image contributes all three DeepStack planes. The combined Rust path injects the two projections into their own placeholders and checks their joint context budget. [DuplexJev reference](https://github.com/adventists-ai/duplexjev/blob/b851ea57ba48b351bb9381d6c16d6d10619a9d6b/vllm_plugin/duplexjev_vllm/vision_model.py)

Port 36206 tests a 32×32 red image and 11,520-sample clip with Q4_0 Thinker and audio weights, the lossless F32 image projector and F16 KV. The vision oracle passes all 32 checkpoints with worst rRMSE `8.824e-6`. The audio projection has rRMSE `1.257e-6`. The combined CPU prompt matches all 93 token IDs. CPU, Auto and strict Vulkan each match all three same-GGUF prediction IDs. Worst logits rRMSE is `6.695e-4` on CPU and `1.151e-3` on both device policies, against `0.03`. Each device probe records six resident decoder calls and 534 Vulkan audio projections. The independent full-prefix forward takes 158.682 s.

The first server build returns HTTP 404 on all three audio routes with separate projectors. The route fix recognizes the second projector. The same invalid empty requests return HTTP 400 after the fix. An over-budget combined prompt, invalid image upload, and attachment/placeholder mismatch all return 400 before SSE starts. CLI and server startup reject swapped projector components. CLI also rejects an expanded prompt over its context limit.

CPU, Auto and strict Vulkan pass combined CLI chat, HTTP batch and SSE, and single and grouped JEV. Both JEV modes select Red. CLI and HTTP probabilities match within each policy, and the largest CPU-to-device score difference is `3.684e-8` against `1e-7`. Each device server records 14 resident decoder calls and 712 Vulkan audio projections. Image encoding remains on CPU. HTTP batch wall times for this fixture are 192.516 s on CPU, 67.969 s on Auto and 67.153 s on Vulkan. [Entrypoint results](#coverage-matrix) / [Same-host timings](performance.json)

An additional serial speech request asks for the image color in one word. Q8_0 Talker and code2wav produce `red` with 13 speech tokens and 12,480 samples through CLI WAV, HTTP WAV and PCM SSE on all three policies. Device-to-CPU waveform rRMSE is `1.755e-5` for batch and `3.227e-5` for SSE against `0.01`. This run uses the split-projector builds identified above. [Serial speech entrypoints](#coverage-matrix)

### 2026-12-01 Standalone video prompt boundary

The original M3 Max CPU CLI returned `red` for a two-second, 2 FPS red video with Q4_0 Thinker and the lossless vision projector. The trace had two 64-token vision spans. The Transformers 4.57.6 video processor derives `<0.2 seconds>` and `<1.2 seconds>` from the frame indices and FPS. Rendering the pinned template with those timestamps and the original grids gave 163 prompt IDs. The old runtime gave 151 IDs and emitted the first vision start at index 3, where the reference began the timestamp. [Original video prompt evidence](#coverage-matrix)

### 2026-12-01 Q8_0 Talker activation rounding

On the original Q8_0 activation path, the first prefill FFN gate has an input rRMSE of `1.288e-5`. One of 7,168 activation codes changes from 26 in the reference to 27 in Rust, and two block scales differ. At decode step 12, the attention output projection in the second layer has 43 changed codes. Rust selects 4427 and the reference selects 5153. The checkpoint comparison uses the same GGUF and teacher sequence.

The F32-activation trial retains the Q8_0 weights and uses the shared weight-only projection path. CPU, Auto and strict Vulkan each match all 19 greedy checks, including ID 5153 at step 12. The largest logits rRMSE is `2.027e-6` against `0.03`. Both device waveforms have rRMSE `3.632e-5` against CPU using the `0.01` gate. The final Talker constructor selects this mode for Q8_0. [Activation replay](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-01 Timed video prefill and image regression

The 50×34 fixture has nine frames at 3.5 FPS. Both the runtime and Transformers 4.57.6 sample frames `[0, 2, 4, 6, 8]` and resize them to 64×32. The third temporal patch duplicates the final frame. Each patch contributes two vision tokens and a timestamp marker. The runtime matches all 49 prompt IDs and every rotary position exactly.

The F32 vision comparison passes all 96 checkpoints across the three temporal patches. The worst rRMSE is `4.636e-4` against `0.001`, and the minimum cosine is `0.9999999004` against `0.999999`. On CPU with Q4_0 Thinker and F16 KV, both prediction rows pass and both greedy IDs agree, including the stop. The largest logits rRMSE is `2.027e-4` against `0.03`. On the M3 Max with four threads, the CLI takes 69.47 s and the independent full-prefix Thinker forward takes 78.12 s. The latter uses independently dequantized weights and excludes video encoding. [Artifact hashes and numerical results](#2026-12-01-native-video-and-speech-verification-on-port-34552)

On the same Mac, the CPU CLI, HTTP batch and SSE each return `red`. The server mounts the video route with only the vision projector. Strict Vulkan also returns `red` for video alone or combined with an image and audio. Both video JEV modes select Red with zero CLI-to-HTTP probability differences. The server records 14 resident decoder calls. Invalid upload, context and placeholder inputs return 400. The video HTTP batch takes 29.15 s and the mixed HTTP batch takes 66.80 s. The separate red-image smoke test returns `A solid,` across strict Vulkan CLI, HTTP batch and SSE. Both image JEV modes also select Red with zero CLI-to-HTTP probability differences, and that server records 14 resident decoder calls. [Entrypoint evidence](#2026-12-01-native-video-and-speech-verification-on-port-34552)

With a 51-token context, the same video exercises the strict Vulkan model contract at prefill and through two incremental steps. The greedy choices match CPU through both steps. Worst relative L2 is `5.336e-4` for logits and `4.911e-4` for KV, against `0.05`.

FFmpeg 9 removed the old `-vsync` option, and the FFmpeg executable on 36206 predates `-fps_mode`. The raw frame decoder assigns a synthetic constant-rate timeline so both versions emit the same sampled frames. The model timestamps use the original frame indices and FPS. The FFmpeg 9 fixture regression and all 41 Python oracle tests pass. The full Rust library suite increases from 2,118 to 2,121 passed with the same nine failures. Qwen3.5-0.8B text, image, n-gram and image-plus-tools entrypoint regressions also pass.

Port 36206 verifies the streamed Linux executables before starting the test. The Auto CLI records resident RADV prefill and decode. The SSH connection then closes before the new RADV acceptance results can be collected. [Remote validation status](#2026-12-01-native-video-and-speech-verification-on-port-34552)

### 2026-12-01 Released HiFT pitch precision

With identical mel and seed-0 excitation, the old M3 Max runtime's waveform rRMSE against the released HiFT is `0.026469` against `0.01`. The pinned inference computes all five pitch convolutions, ELUs and the classifier in F64, then casts to the mel dtype. The Rust predictor now does the same on the CPU pool. The remaining HiFT device path includes source projection, convolution, STFT and iSTFT.

The same-mel replays pass for M3 Max CPU and strict Vulkan, Linux x86-64 CPU, and EPYC 9334 CPU and RADV on port 34552. The worst waveform rRMSE across the 13 replays is `2.517e-5`. The six EPYC replays include final and nonfinal inputs, with worst waveform rRMSE `2.150e-5`. Strict RADV records 83 component calls per replay. The 34552 host downloaded and verified all 57 pinned ModelScope files directly, totaling 40,332,620,227 bytes.

The archived 64-frame Flow and nonfinal fixtures each pass all 15 independent checkpoints on M3 Max CPU and strict Vulkan. The longer fixture's HiFT stage 0 rRMSE is at most `1.719e-6` against `0.001`. CLI speech and HTTP WAV, PCM and SSE each return 17,280 samples at 24 kHz on both policies. Vulkan-to-CPU PCM16 waveform rRMSE is `4.559e-5` for batch and `5.048e-5` for SSE.

In the cross-architecture replay, the archived Flow mels differ by rRMSE `7.556e-6`. Giving these two mels and the same noise to the independent F64 HiFT produces waveform rRMSE `0.150696`. The patched runtime reproduces the difference at `0.150766`. The cross-architecture waveform comparison still exceeds `0.01`. [Same-input, entrypoint and cross-architecture results](#2026-12-01-talker-packed-projections-and-connected-speech)

The source `talker/hift.pt` replay also covers export rounding. With the original weight-normalization parameters and release-style F64 pitch, both final inputs and the nonfinal input agree with the fused GGUF on all 21 comparisons. The worst waveform rRMSE is `7.308e-4` against `0.01`. On the same inputs the worst F0 rRMSE is `9.350e-8`. The full Rust library run adds one passing test, with 2,122 passes, 313 ignored and the same nine failed test names as the baseline.

### 2026-12-01 Native video and speech verification on port 34552

The EPYC 9334 / RADV NAVI31 build uses the verified runtime source from `3ec301220` and Mesa 25.2.8. With Q4_0 Thinker, F32 vision, Q4_0 audio for mixed requests and F16 KV, CPU, Auto and strict Vulkan agree on `red` through CLI, HTTP batch and SSE. Single and grouped JEV probability differences between CLI and HTTP are zero within each policy. The device servers each record 14 resident Thinker calls. [Artifact and entrypoint results](#2026-12-01-native-video-and-speech-verification-on-port-34552)

The independent vision reference passes all 96 checks with worst rRMSE `4.723e-4` against `0.001`. The 49 prompt IDs, sampled frames and rotary positions agree exactly. Both Q4_0 logits and greedy comparisons pass, including the stop token, with worst rRMSE `2.923e-4` against `0.03`. The strict Vulkan prefill and two incremental steps also pass the CPU contract. Worst relative L2 is `2.959e-4` for logits and `4.238e-4` for KV against `0.05`. [Numerical results](#2026-12-01-native-video-and-speech-verification-on-port-34552)

The four-thread video CLI takes 80.08 s on CPU, 18.83 s on Auto and 37.39 s on strict Vulkan. The independent Thinker forward takes 180.12 s after video projection. The CPU and device jobs overlap, and CLI times include startup. [Timings](performance.json)

Native F32 speech on CPU, Auto and strict Vulkan emits identical sampled Talker IDs and 17,280 samples. CLI WAV and HTTP WAV, PCM and SSE pass. Both device policies give PCM16 rRMSE `4.757e-5` for HTTP batch and `5.845e-5` for SSE against the same-host CPU at the `0.01` gate. Native CPU versus M3 Max CPU waveform rRMSE is `0.148880` on the same prompt and seed. [Speech and cross-architecture results](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-02 Native F16 and BF16 speech

On port 34552, matching F16 and BF16 Talker and Code2Wav exports pass CLI WAV and HTTP WAV, PCM and SSE on CPU, Auto and strict Vulkan. All six lanes produce 17,280 samples from 18 speech tokens. Prompt, text and sampled ID comparisons pass. Each device HTTP lane records 2,552 Vulkan projections. All 114 independent same-GGUF Talker logits and greedy checks pass at rRMSE `0.005` and cosine `0.99998`.

| Format | Worst CLI or HTTP batch waveform rRMSE | Worst HTTP SSE waveform rRMSE | Worst Talker logits rRMSE |
| --- | ---: | ---: | ---: |
| F16 | `3.749e-5` | `4.942e-5` | `2.997e-6` |
| BF16 | `0.003639` | `0.002742` | `3.215e-6` |

The four-thread F16 CLI takes 33.72 s on CPU, 10.88 s on Auto and 11.91 s on strict Vulkan. BF16 takes 56.33 s, 18.38 s and 21.35 s respectively. The waveform gate is `0.01`. [Numerical results](#2026-12-01-talker-packed-projections-and-connected-speech) · [Timings](performance.json)

### 2026-12-02 Connected cross-architecture reference

One serialized seed-0 fixture supplies the same prompt conditioning, 18 speech IDs and explicit noise to the pinned PyTorch Flow on M3 Max and EPYC 9334. The F32 Flow GGUF file and tensor digests agree across hosts. Both HiFT runs use the original `talker/hift.pt` with its live weight normalization and the release F64 predictor. The source checkpoint and each exchanged mel are hash-verified.

The first recorded Flow difference is `mu` at rRMSE `1.066e-6`. The four velocities and final mel pass their component tolerance, with final mel rRMSE `3.612e-5`. The connected official waveform fails at `0.373664` against `0.01`. Feeding each HiFT the identical mel from either Flow host gives cross-host waveform rRMSE at most `3.101e-5`. Swapping which mel a single HiFT consumes gives waveform rRMSE about `0.37365` on either host. The oracle therefore reproduces the waveform sensitivity from Flow rounding with fixed weights and explicit noise. [Connected and fixed-input results](#2026-12-01-talker-packed-projections-and-connected-speech)

### 2026-12-02 Resumable Talker and full-duplex boundary

The pinned Tag implementation keeps a Talker decode state while Thinker text arrives. Its FILL consumes up to five available text IDs. An unfinished empty prefix repeats the last input. The final FILL repeats that row, consumes the remaining text and appends TASK. Rust now uses this state for the existing complete-text speech entrypoints and can resume it with an extended token prefix. Updates preserve the consumed prefix and respect the session context budget. [Pinned Talker schedule](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/talker_tag.py#L340-L363)

The real F32 session regression exercises partial, empty and final FILLs while retaining the KV state on M3 Max CPU and strict Vulkan. It also checks that each advance restores the outer compute policy. The full-text CLI and HTTP WAV, PCM and SSE pass on both policies. All 19 sampled IDs agree with the preceding runtime and both full-text waveform comparisons are inside the existing tolerance. [Session results](#2026-12-01-talker-packed-projections-and-connected-speech)

The M3 Max CPU replay at temperature `0.6` and seed `7` also preserves all 17 sampled IDs through EOS against the preceding runtime. Its waveform passes the same gate. [Seeded replay](#2026-12-01-talker-packed-projections-and-connected-speech)

Port 31664 verifies the same resumable test on EPYC 9334 CPU and strict RADV Vulkan. Its build uses commit `88818187b`. The host downloaded and checked 57 pinned files directly, totaling 40,332,620,227 bytes. F32 CLI WAV and HTTP WAV, PCM and SSE pass on CPU, Auto and strict Vulkan. All 57 independent Talker rows pass the logits tolerance and match the greedy IDs. Worst Talker logits rRMSE is `1.871e-6`. The device waveform rRMSE is at most `5.846e-5` against `0.01`, and each device server records 2,552 Vulkan projections. The four-thread CLI takes 148.832 s on CPU, 50.093 s on Auto and 57.812 s on strict Vulkan with other jobs on the same host. [Results and hashes](#2026-12-01-talker-packed-projections-and-connected-speech) · [Timings](performance.json)

At `88818187b`, the Rust audio chat consumed the upload and completed Thinker generation before Talker output. The released endpoint also receives microphone samples during playback. Its live layer uses the WebSocket protocol, Silero, DuplexJev turn checks, cancellation and playback history. [Pinned duplex policy](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/duplex.py)

### 2026-12-02 Native WebSocket and Silero

The native route uses the pinned Tag handoff and event vocabulary for audio append, commit, reply, barge-in and playback. A connection owns its input audio, VAD, epoch and playback ledger. A resumed speech frame invalidates pending turn checks. Thinker and Talker overlap via a bounded prefix channel. The matching CLI and HTTP batch speech use the shared synthesis engine. [Pinned Tag handoff](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/proc.py#L195-L253) · [Pinned transport](https://github.com/vllm-project/vllm-omni/blob/a8576ccb725c4e21cd13c3eb5f9a546b21149d2b/docs/serving/realtime_duplex_api.md)

The Silero export on port 31664 has SHA256 `c00d657aa45c3c62f084ef8d62a14c7301551a359be79bc69b35d4f3b478381c`. The same five recurrent frames yield probability max_abs `6.735325e-6` at a `1e-5` gate and state max_abs `2.1457672e-5` at a `5e-5` gate. The carried sample context matches exactly. The replay uses ONNX Runtime and the native Rust module linked against the existing release-fast operators. [Converter and replay commands](../../converter/sophon_realtime/README.md#silero-vad)

Self-review found early commits that lost the silence endpoint, an interruption that committed more audio than the client had confirmed, stale score jobs, and reply prompts that retained old camera frames and could exceed context. The follow-up seals the same input item before commit, preserves the acknowledged audio position, discards obsolete score work before prefill, attaches the latest frame to the current turn and drops the oldest history if the new turn otherwise overflows.

The `67f0b7ab` source build on port 31664 passes the strict Vulkan camera-and-speech WebSocket fixture. With a 32×32 red image and 16 kHz spoken input, the response transcript is `红`, with 12,480 PCM16 samples at 24 kHz and a matching playback acknowledgement. An invalid camera frame is rejected before the valid request. The server records six resident Vulkan Thinker calls, 1,454 Vulkan component projections and 1,440 Vulkan host-linear calls. First PCM arrives 94.19 s after response creation on this host. [Camera receipt](#2026-12-02-native-websocket-and-silero)

For a separate automatic-turn fixture, the pinned vLLM-Omni VAD with ONNX Runtime and the Rust WebSocket emit speech start at 84 ms and speech stop at 1,440 ms. The first strict Vulkan pass of that fixture stops at Thinker prefill because the diagnostic run enabled `RMI_PARITY_TRACE`. Retests use compute logging for the device path, and track this earlier failure separately. [VAD timing reference](#2026-12-02-native-websocket-and-silero)

The reviewed source passes four live audio scenarios on both Auto and strict Vulkan. The client defers a manual commit, creates a response and acknowledges its 94,080 PCM16 samples. The automatic check decides to listen at P(finished) `0.135901`. A spoken interruption cancels an active response after its first 2,880 samples. The next committed utterance receives a new reply and playback acknowledgement. New connections allocate distinct session IDs. Both policies record 31 resident Vulkan Thinker calls. The manual PCM comparison gives rRMSE `0` against `0.01`. The first PCM arrives in 43.91 s on Auto and 43.02 s on strict Vulkan. CPU replay is tracked separately. [Device results](#2026-12-02-native-websocket-and-silero)

The strict Vulkan fallback replay sends 2,600 ms of silence after the voiced clip with a 2.0 s fallback. The server commits the input and creates a reply from the incoming frames. The reply completes with 94,080 samples at 24 kHz, a playback acknowledgement and 11 resident Vulkan Thinker calls. First PCM arrives 72.37 s after response creation. [Silence fallback receipt](#2026-12-02-native-websocket-and-silero)

With the same `67f0b7ab` configuration, the CPU automatic-listen and fresh-connection cases pass. On the original manual and barge-in cases, the 620 s client deadlines expire after nine manual chunks and seven chunks from the second reply. The interrupted reply emits one chunk and terminates as `cancelled`. CPU speech boundaries remain 84 ms and 1,440 ms, with P(finished) `0.136341` and P(backchannel) `0.031249`.

A three-token manual reply ("只回答：好。") completes on CPU and strict Vulkan with the same control-event sequence and 11,520 PCM16 samples each. The waveform rRMSE is `2.72e-5` against `0.01`, with max_abs `3.05e-5`. First PCM arrives in 91.41 s on CPU and 53.56 s on Vulkan. The corresponding reply wall times are 139.78 s and 67.19 s. Vulkan records three resident Thinker calls. [CPU and short reply receipts](#2026-12-02-native-websocket-and-silero)

The backchannel change pins eligibility to the score submission time so a slow forward pass does not consume the input window. The fallback waits for an eligible short utterance's score. The session regression covers an old in-flight score, playback acknowledgment after cancellation, the original item ID, and the combined spoken history. The prompt regression compares the prefilled assistant prefix using the real tokenizer, including a BPE merge across the generation prompt boundary. This build predates the independent scorer and speculative draft runtime.

The strict Vulkan retest after merging main (`89af80b1`) returns the same `红` transcript and 12,480-sample PCM hash for the camera import fixture on 31664. It rejects the malformed frame, acknowledges playback and records six resident decoder calls. First PCM arrives in 151.65 s on this replay. [Camera receipt](#2026-12-02-native-websocket-and-silero)

On the same build, a fixed 16 kHz synthetic `嗯嗯` interrupts the stream and yields P(backchannel) `0.002002`, below the `0.5` gate. The initial cancellation exposes a playback error when committing the first 120 ms credits the full Thinker caption while Talker synthesis is still running. The follow-up uses the completed waveform duration when the Talker terminates and estimates the heard prefix from the acknowledged duration while audio is incomplete. The caps are six Chinese characters or twelve English characters per second.

Build `e20d0e65` reports an empty cancelled transcript for the same 120 ms acknowledgement. The corrected scoring prompt yields P(backchannel) `0.996792`. A separate `嗯，对` after 520 ms of acknowledged audio yields `0.998813`, retains the heard prefix `早晨锻`, and produces ten PCM deltas on a linked continuation before the client deadline. The next change preserves the original turn even when acknowledged audio has yet to form a complete character. The camera replay on `e20d0e65` repeats the same transcript and waveform hash with first PCM after 217.05 s. [Replays](#2026-12-02-native-websocket-and-silero)

Build `73be0cda` completes both strict Vulkan continuations with a five-token reply budget. The 120 ms case restarts from the original input with P(backchannel) `0.994680` and returns 73,920 PCM samples. The 520 ms case retains `早晨锻`, continues with `练有助于唤醒身体、` at P(backchannel) `0.998400`, and returns 48,000 samples. Both link the new response to the cancelled reply, finish as `completed` and accept an acknowledgement on the original playback item afterward. First continuation PCM arrives after 55.06 s and 40.71 s, respectively. The server records 38 resident Vulkan Thinker calls across the two cases. [Reproduction](README.md#realtime-voice-replay) · [Receipts](#2026-12-02-native-websocket-and-silero)

The M3 Max library run reports 2,133 passed, nine failed and 315 ignored. All nine failure names match the timed-video baseline. The Python converter and oracle suite passes 77 tests. [Review checks](#2026-12-02-native-websocket-and-silero)

### 2026-12-02 WebSocket session resume

The session worker retains pending input, inference, playback and the sequenced event journal across a transport drop. A successful `session.resume` rotates the credential, sends `session.resumed`, then replays events after the supplied cursor in their original order. The server keeps detached sessions in the same process for 30 seconds. The journal keeps up to 120 seconds, 4,096 events and 8 MiB per session. Self-review limited lease renewal to accepted reattachments and made terminal sessions reject queued resume attempts. [Pinned wire reference](https://github.com/vllm-project/vllm-omni/blob/a8576ccb725c4e21cd13c3eb5f9a546b21149d2b/docs/serving/realtime_duplex_api.md)

The same replay fails the capability check on `73be0cda` and passes on reviewed source `8cb8d3c0` on port 31664 for CPU, Auto and strict Vulkan. It buffers the input before disconnecting, replaces an attached socket, and resumes a reply after its first PCM delta. All three policies preserve the session and response IDs, replay sequence 11 exactly, complete one reply and accept playback acknowledgement afterward. Attachments advance through generations 2, 3 and 4. Revoked credentials, a future cursor, a pruned cursor, explicit close and the 30-second disconnect expiry are all exercised. The CPU and strict Vulkan runs use `/v1/realtime`. Auto uses `/v1/duplex`. [Replay command](README.md#realtime-voice-replay)

Each policy returns 11,520 PCM16 samples. CPU and strict Vulkan respectively match the earlier uninterrupted waveform at rRMSE `0`. CPU versus either device policy gives rRMSE `2.72e-5` against `0.01`. Auto and strict Vulkan each record three resident decoder calls. The local realtime module suite passes seven tests, including exact replay, acknowledgement, TTL pruning and capacity overflow. [Runtime receipts](#2026-12-02-native-websocket-and-silero)

An isolated long manual reply on CPU at `8cb8d3c0` completes in 598.45 s with a 1,800 s client deadline. First PCM arrives 87.30 s after `response.created`. The server delivers 94,080 samples at 24 kHz and acknowledges playback. Each comparison with the earlier Auto and Vulkan replies gives rRMSE `3.40e-5` against `0.01`. The earlier 620 s timeout and the long second reply after a barge-in are recorded with their original results. [Long reply receipt](#2026-12-02-native-websocket-and-silero)

### 2026-12-02 Speculative realtime replies

The turn scorer and draft use separate state over shared weights. The pinned policy schedules drafts after the silence threshold and holds their output until approval. Rust can also release a completed draft that is still valid. Speech resumption cancels the previous draft, and late worker updates are discarded by job identity. [Pinned Sophon policy](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/duplex.py#L477-L497)

On port 31664, the first CPU build `5a690666` reproducibly exits with `SIGSEGV` when the scorer and draft publish work to the same `ComputePool`. Both dispatchers could pass the idle check and replace the same closure and argument pointers. `dbc73c26` holds one mutex across publication, execution and reclamation for both dispatch methods. A model-free concurrent test stalls on the original pool and passes 100 repeated runs on the repaired one. The default-feature M3 Max library suite passes 1,989 tests, with 136 ignored. A separate before/after build of ordinary Qwen3-0.6B Q4_0 preserves all prompt and generated IDs and all 3,950,336 logit values exactly. [Recorded results](#2026-12-02-native-websocket-and-silero)

With the Q4_K Thinker and audio, F16 Thinker KV, and F32 Talker, Code2Wav and VAD, CPU, Auto and strict Vulkan pass the release and discard cases on `dbc73c26`. The worker and scorer overlap on each policy. The draft stays private until approval. The client then acknowledges a completed 11,520-sample reply. Resumed speech cancels the old draft and blocks its late events. Auto and strict Vulkan each record ten resident Thinker calls. [Replay commands](README.md#realtime-voice-replay)

Against the same build with `SOPHON_SPEC_AT=0` on strict Vulkan, waveform rRMSE is `2.72e-5` on CPU and `0` on Auto and strict Vulkan at the `0.01` gate. The client waits for private PCM in the enabled lanes before sending the remaining silence. First PCM after `response.created` arrives in 1.39 ms on CPU, 2.93 ms on Auto and 1.38 ms on strict Vulkan. The disabled Vulkan replay takes 67.20 s from `response.created` to first PCM. [Runtime receipts](#2026-12-02-native-websocket-and-silero)

The strict Vulkan camera and speech replay on the same build rejects the malformed frame, returns `红`, and acknowledges 12,480 PCM16 samples with the same hash as the earlier replay. The server records six resident Thinker calls. [Camera receipt](#2026-12-02-native-websocket-and-silero)

### 2026-12-02 Matching Q4_K audio and Thinker on native RADV

Port 31664 runs release-fast build `88818187b` on an EPYC 9334 with RADV NAVI31 and Mesa 25.2.8. The server uses Q4_K for both the Thinker and audio encoder/projector, F16 Thinker KV, and four threads. The host converted the verified ModelScope shards and kept both GGUFs there. The conversion used the existing quantizer with 16 workers and a 64-block search batch. A synthetic sample and two source-tensor slices produced identical bytes when the work was split into different batch sizes. [Weight, input and executable hashes](#2026-12-01-audio-encoder-and-projector-activations)

CLI transcription and HTTP batch/SSE return `你好` with token `108386` on all three policies. Both JEV routes and their CLI equivalents choose `A`, with zero CLI-to-HTTP probability difference within each policy. The largest CPU-to-device difference is `3.457e-6` for single JEV and `1.922e-6` for grouped JEV. Both exceed the historical `1e-7` comparison. Auto and strict Vulkan have identical JEV probabilities, and each HTTP run records eight resident decoder calls and 534 audio projections on Vulkan. [Entrypoint and JEV results](#2026-12-01-audio-encoder-and-projector-activations)

The CPU waveform input passes the independent audio mel, encoder and projector checks with worst rRMSE `7.686e-6`. All six Thinker logits and greedy comparisons against independently dequantized same-GGUF weights pass, including the EOS prediction. The worst rRMSE is `1.481e-4` on CPU and `2.765e-4` for both Vulkan policies against `0.03`. The built-in device contract passes prefill and two incremental steps, with worst logits relative L2 `5.577e-4` and KV relative L2 `3.059e-4` against `0.05`. Neither device policy reports CPU replay. [Oracle and resident decoder results](#2026-12-01-audio-encoder-and-projector-activations)

The four-thread CLI takes 37.44 s on CPU, 20.39 s on Auto and 30.71 s on strict Vulkan including startup. The independent CPU Thinker takes 209.72 s for the two full-prefix predictions after audio projection. Other jobs share the host. [Timings](performance.json)

### 2026-12-02 Native Q4_K F32 KV

On 31664, the `dbc73c26` executable uses Q4_K weights, F32 KV, four threads, the text prompt `你好，请简短介绍自己。` and the existing greedy budget of eight tokens. The independent Transformers 4.57.6 full-prefix replay uses the same GGUF and F32 activations. All 15 prompt IDs and eight greedy predictions match. The largest logits rRMSE is `3.14e-6` against `0.03`. The minimum cosine is `0.999999999998` against `0.999`. Step 0 covers the prompt-end prediction and the other seven cover incremental decoding. The original F32-KV runs using different artifacts remain recorded with their failures. [Weight and comparison records](#numerical-evidence)

The trace CLI takes 82.05 s including startup. The same-host independent forward over the teacher-forced prefix takes 176.05 s with layer-by-layer weight decoding. Strict Vulkan rejects F32 KV at both the CLI and server startup with an explicit F16 requirement.

With the matching Q4_K audio projector and the same F32 KV configuration, the 16 kHz fixture and prompt `请转录这段语音。` produce `你好` and token `108386`. The same-GGUF mel, audio encoder and projector comparisons pass with worst rRMSE `7.69e-6`. The Thinker match includes two prediction rows for transcription and EOS, with maximum logits rRMSE `1.69e-6` against `0.03`. The CPU CLI, HTTP batch and SSE agree on the transcription and emitted token. [Audio and Thinker receipts](#2026-12-01-audio-encoder-and-projector-activations)

CPU and Auto text batch and SSE return the same eight-token text as CLI. Both policies select A in the single and grouped text JEV routes. CLI-to-HTTP differences and the CPU-to-Auto probability difference are zero. The Auto server records 20 CPU Thinker calls, with zero resident Vulkan calls. [Timings](performance.json) Both audio JEV CLI calls choose A. The first audio HTTP single JEV reaches its 360 s client timeout while the CPU runtime is processing the request. A targeted retry gives the two JEV requests a 1,200 s client window and reuses the first run's successful batch and SSE output. Single and grouped JEV both select A with zero CLI-to-HTTP probability difference. They take 277.48 s and 264.68 s on the shared host. [Text entrypoint receipts](#numerical-evidence) · [Audio timeout receipt](#2026-12-01-audio-encoder-and-projector-activations)

The Auto audio CLI replay keeps 178 Vulkan audio projection calls and two CPU Thinker calls. Using the same independent projected reference, all audio checkpoints pass with worst rRMSE `3.59e-5`. Both Thinker prediction rows and greedy IDs pass against the retained independent F32-KV logits, with worst rRMSE `6.97e-6` against `0.03`. The first Auto CLI single-JEV attempt reaches its 360 s test timeout. The targeted replay completes the CLI and both HTTP JEV routes, and batch/SSE return the same transcription and token as CPU. The retry server records 534 Vulkan audio projections, eight CPU Thinker calls and zero resident Vulkan decoder calls. The CLI-to-HTTP score differences are zero within each policy. CPU-to-Auto probability differences are `5.25e-7` for single and `2.85e-7` for grouped, above the historical `1e-7` comparison. Both policies select A. [Audio receipts](#2026-12-01-audio-encoder-and-projector-activations) · [Timings](performance.json)

### 2026-12-02 Q4_0 image and audio with F32 KV

The M3 Max release-fast replay uses Q4_0 Thinker and audio GGUFs, the lossless F32 vision projector, four threads and a 256-token context. The request supplies a 32×32 red image and 7,587 mono PCM16 samples at 16 kHz. The independent Transformers 4.57.6 full-prefix reference uses the same GGUFs and F32 KV. CPU and Auto match all 99 prompt IDs and both prediction IDs, `1151` and `151645`. The CLI emits `red`.

| Compute | Vision checks and worst rRMSE | Audio checks and worst rRMSE | Thinker logits and worst rRMSE |
| --- | --- | --- | --- |
| CPU | 32/32, `4.70e-5` | 3/3, `4.16e-6` | 2/2, `1.59e-5` |
| Auto | 32/32, `4.43e-5` | 3/3, `5.82e-6` | 2/2, `1.46e-5` |

The first CPU-to-Auto vision difference appears after block 0 at rRMSE `1.26e-7`. Both policies pass the original vision and audio checkpoint gates. The Thinker logits pass `0.03` rRMSE and `0.999` cosine. Auto records 178 Vulkan audio projections and three CPU Thinker calls in the CLI trace. Strict Vulkan CLI and server startup both report that the resident decoder requires F16 KV.

The CLI, HTTP batch and SSE return `red` with emitted ID `1151` on CPU and Auto. Single and grouped JEV select A (Red) with identical CLI and HTTP probabilities within each policy. Across policies, the maximum difference is `7.28e-11` for single JEV and zero for grouped JEV, within `1e-7`. Malformed image data returns HTTP 400 before streaming on both policies. The Auto server records 712 Vulkan audio projections and 12 CPU Thinker calls across the four valid requests. [Entrypoint receipts](#coverage-matrix)

The traced CLI takes 225.75 s on CPU and 175.09 s on Auto, including load and trace writes. The independent Thinker forward takes 62.71 s with layer-by-layer GGUF decoding. Other workloads share the host. [Timings](performance.json)

### 2026-12-02 Stacked realtime camera frames

The released Sophon adapter keeps the first nonempty entry of `video_frames` in each append. A subsequent append can replace that frame. [Pinned implementation](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/duplex.py#L345-L350)

The Rust regression sends PCM audio, an empty frame entry, a red PNG and a blue PNG through `input_audio_buffer.append`, then commits the turn. The append fails on `6c20d5334` even with a compatible vision projector. With the fix, the committed turn contains the red frame. The existing native camera replay on port 31664 covers voice input with a single frame. [Native camera receipt](#2026-12-02-native-websocket-and-silero)

The automatic-commit regression schedules a draft with a current frame, then advances its age past three seconds. Before the fix the committed turn omits the frame while retaining its draft. After the fix the worker is cancelled. The fresh-frame control keeps its worker. All 15 realtime tests pass with `cargo test --offline --lib app::server::realtime`.

On M3 Max with MoltenVK, all 10 realtime tests pass. The `release-fast` library run with `vulkan,parity-trace` has 2,144 passes, 9 failures and 315 ignored tests, compared with 2,143 passes, the same 9 failures and 315 ignored tests on the baseline.

<details>
<summary>Failure names in both library runs</summary>

- `models::diffusion::z_image::dit::tests::attention_matches_the_ggml_neon_softmax_and_value_reduction`
- `models::diffusion::z_image::dit::tests::silu_mul_inplace_matches_ggml_neon_activation_dit`
- `models::diffusion::z_image::dit::tests::torch_mt19937_recomputes_the_final_sixteen_values`
- `models::gemma4::trunk::tests::failed_later_gemma4_chunk_preserves_successful_prefix`
- `models::gemma4::trunk::tests::gemma4_trace_rows_match_batch_one_raw_bits`
- `vulkan::matmul_iq::gpu_cpu_parity::q4_k_tiled_tail_chunk_bitwise`
- `vulkan::nemotron_h::tests::ssm_dt_matches_cpu_bits`
- `vulkan::nemotron_h::tests::ssm_norm_matches_cpu_bits`
- `vulkan::ops::tests::pivo_operators_match_the_host_kernels`

</details>

### 2026-12-02 Speech resumption after an automatic reply

The pinned Tag adapter prepends the previous utterance and suppresses its automatic reply when speech resumes within the two-second merge window. Rust uses the same energy-onset signal. It keeps the playback item available for acknowledgement and an eligible backchannel continuation. [Pinned implementation](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/duplex.py#L386-L396)

The queued and active reply regressions fail on `cef9f3407` and pass with the fix. They compare all 6,400 merged samples in order, check that late PCM from the cancelled reply is dropped, and retain the acknowledged prefix. The boundary regression covers a manual reply, an expired or disabled merge window, `listen_only`, and a merge that would cross the 60-second input limit.

All 13 realtime tests pass on M3 Max with MoltenVK. The `release-fast` library run with `vulkan,parity-trace` reports 2,147 passed, 9 failed and 315 ignored. The `cef9f3407` baseline reports 2,144 passed, with the same [nine failures](#2026-12-02-stacked-realtime-camera-frames) and 315 ignored.

Build `1195bd0b7` passes a real-weight `/v1/realtime` replay on M3 Max and MoltenVK 1.4.2. It uses Q4_0 Thinker and audio, F16 Thinker KV, F32 vision, Talker, Code2Wav and Silero VAD, and four threads. The client enables automatic reply after 300 ms of silence and sets the Silero threshold to 1.0 to exercise energy-based merging. It resends the 16 kHz clip after `response.created`. The automatic reply emits `output_audio_buffer.cleared` and terminates as `cancelled` after 8.88 ms, with zero PCM deltas. The client then manually commits the merged input, receives 11,520 PCM16 samples at 24 kHz from a new reply, and acknowledges playback.

The same server accepts a camera append with an empty entry, a red PNG and a blue PNG alongside the spoken clip. It answers `红`, returns 12,480 PCM16 samples and accepts the playback acknowledgement. The two replays log eight resident Vulkan Thinker calls. A separate static red-image request returns `red` in CPU and strict Vulkan CLI and HTTP chat, with HTTP 200 in both policies. [Runtime receipts](#2026-12-02-native-websocket-and-silero)

The five-frame VAD comparison against the pinned graph on ONNX Runtime 1.32.0 passes. Maximum absolute error is `7.99e-6` for the probability and `2.55e-5` for recurrent state, against `1e-5` and `5e-5`. The copied input context matches exactly.

### 2026-12-02 M3 Max Q8_0 Thinker with F32 KV

The M3 Max run verifies the size and SHA256 of 21 required local Thinker source files from the pinned ModelScope revision. The 34,829,147,264-byte Q8_0 export passes the independent sampled export checks across 707 tensors, with worst per-tensor rRMSE `0.00745` against `0.01`.

CPU build `1195bd0b7` runs the same 15-token prompt and eight greedy steps with F32 KV and four threads. The independent Transformers 4.57.6 full-prefix reference uses the same GGUF and weight-only activations. All 15 prompt IDs and eight greedy predictions match. Logits pass with worst rRMSE `8.24e-6` against `0.03` and minimum cosine `0.999999999967` against `0.999`. The earlier rounded-activation failure remains in the historical record. [Thinker receipts](#numerical-evidence)

The trace CLI takes 188.03 s including startup and tracing. The same-host independent full-prefix forward takes 92.30 s with layer-by-layer decoding. Strict Vulkan rejects F32 KV at both CLI and server startup and reports the F16 requirement.

CPU and Auto return the same eight-token text through CLI, HTTP batch and SSE. The CLI and HTTP single and grouped JEV select A, with zero probability difference across entrypoints and policies. The server records 20 CPU Thinker calls per policy. Auto falls back to CPU decoding with F32 KV. [Entrypoint receipts](#numerical-evidence)

### 2026-12-02 M3 Max Q8_0 audio with F32 KV

The CPU CLI uses matching Q8_0 Thinker and audio GGUFs, F32 KV, four threads and 7,587 mono PCM16 samples at 16 kHz. The pinned DuplexJev and Transformers 4.57.6 references decode those same GGUFs and use F32 activations. Mel, encoder and projector rRMSE are `1.09e-6`, `5.66e-6` and `4.19e-6`, against `1e-4`, `0.03` and `0.03`. All 18 prompt IDs and three greedy IDs match, including EOS. The sample returns `嗯嗯`. Thinker logits have worst rRMSE `1.06e-5` against `0.03` and minimum cosine `0.999999999958` against `0.999`. [Audio receipts](#2026-12-01-audio-encoder-and-projector-activations)

The trace CLI takes 183.92 s. The independent layer-by-layer Thinker forward takes 285.03 s. Other workloads share the host during the runs.

The CPU `/v1/audio/chat` batch and SSE on `2788558e` return the same text and generated IDs `[106287, 106287]` as the CLI. The server records six CPU Thinker calls over the two requests. [Entrypoint receipts](#2026-12-01-audio-encoder-and-projector-activations)

Auto executes 178 Vulkan audio projections and three CPU Thinker calls in the CLI trace. The independent audio comparison has worst rRMSE `6.98e-6`. All three Thinker rows pass against the same independent projected-audio reference, with worst logits rRMSE `8.17e-6` and matching greedy IDs. Auto batch and SSE return `嗯嗯` and match CLI IDs, with 356 Vulkan audio projections and six CPU Thinker calls in total. The Auto trace CLI takes 47.02 s under the host load of that run. Strict Vulkan CLI and server startup reject F32 KV with the F16 requirement. [Auto and strict receipts](#2026-12-01-audio-encoder-and-projector-activations)

### 2026-12-02 Backchannel scoring during reply cleanup

The turn scorer starts after an eligible pause while the interrupted reply is still unwinding. The next response stays queued until the previous worker posts its terminal update. The pinned implementation also starts its turn scorer independently of reply generation. [Pinned turn scorer](https://github.com/adventists-ai/sophon-realtime/blob/ffe67b0b239b45f359e618cff0747fb66357d4df/tag/plugin/sophon_realtime/duplex.py#L447-L456)

The regression holds the cancelled worker open and verifies that the scorer starts, the new turn keeps the acknowledged prefix, and the linked continuation starts after the terminal update. It fails on `dd40dbb82` and passes on `2788558e`. The M3 Max `release-fast` library run with `vulkan,parity-trace` has 2,148 passes, 315 ignored tests and the same [nine failures](#2026-12-02-stacked-realtime-camera-frames) as the baseline. All 14 realtime tests pass.

The strict MoltenVK `/v1/realtime` replay uses Q4_0 Thinker and audio, F16 Thinker KV and F32 speech components. The client acknowledges 520 ms of PCM and sends `嗯，对`. The original reply ends as `cancelled` with transcript `早晨锻`. The scorer returns P(backchannel) `0.9973164` and P(finished) `0.0006606`. The new response links to the original ID, says `练有助于唤醒身体、`, emits 48,000 PCM samples at 24 kHz and completes. Both playback acknowledgements are accepted. The server records 19 resident Vulkan Thinker calls. [Backchannel receipts](#2026-12-02-native-websocket-and-silero)

### 2026-12-02 Matching Q8_0 F32 KV audio JEV

The CPU and Auto CLI and HTTP runs use the 7,587-sample fixture, matching Q8_0 Thinker and audio components, four threads, a 256-token context and a 64-token prefill batch. Single scoring, `block_choice` and default `multi_select` all select A for the fixed audible-speech question. CLI-to-HTTP probability differences are zero for each policy and mode. Each server records six CPU Thinker calls. Auto records 178 Vulkan audio projections.

The CPU-to-Auto probability differences are `1.90735e-6` for single scoring and `9.95398e-6` for both grouped modes. They exceed the historical `1e-7` comparison. In the separate transcription trace with the same WAV and weights, the first measured CPU-to-Auto difference is at mel with rRMSE `1.153e-6`. Projected audio has rRMSE `2.619e-6`. [JEV and audio trace receipts](#2026-12-01-audio-encoder-and-projector-activations)

### 2026-12-02 Session resume during backchannel continuation

The strict Vulkan server from `2788558e` runs on M3 Max with MoltenVK 1.4.2 and four threads. It uses Q4_0 Thinker and audio, F16 Thinker KV and F32 Talker, Code2Wav and Silero VAD. The client acknowledges the first 520 ms, sends `嗯，对` and observes the old reply cancel with `早晨锻`. It disconnects after receiving the linked reply's first PCM delta and reconnects from sequence 33. [Replay command](README.md#realtime-voice-replay)

The server reports the same session and active continuation with a rotated token and attachment generation 2. The first PCM event replays exactly, and events 34 through 69 arrive in order without gaps. The continuation completes with 48,000 samples at 24 kHz. The client acknowledges both playback items and completes a third turn with 11,520 samples. The server records 22 resident Vulkan Thinker calls. [Realtime receipts](#2026-12-02-native-websocket-and-silero)

### 2026-12-02 Matching Q4_0 F32 KV audio JEV

The same 7,587-sample fixture and question run with matching Q4_0 Thinker and audio, F32 KV, four threads and a 256-token context. CPU and Auto select A in single scoring, `block_choice` and default `multi_select`. Within each policy, all three CLI/HTTP probability differences are zero. The cross-policy maximum differences are `2.98023e-7` for single and `2.20537e-6` for each grouped mode, above the historical `1e-7` comparison.

The initial Auto server left no result for the last grouped request. A targeted retry completes the default `multi_select` request in 73.80 s and logs one Vulkan audio frontend call, 178 Vulkan audio projections and two CPU Thinker calls. The retry reuses the existing five successful Auto CLI/HTTP results. [JEV receipts](#2026-12-01-audio-encoder-and-projector-activations)

### 2026-12-02 Serial speech with F32 Thinker KV

The M3 Max runs matching Thinker/audio/Talker/Code2Wav GGUFs with Q4_0 and Q8_0, F32 Thinker KV, four threads, seed 0 and the `brand_zh` voice. The input is the 7,587-sample WAV with the prompt `请转录这段语音。`. CPU and Auto execute the CLI, HTTP batch WAV and HTTP PCM16 SSE for each format. Within each policy, batch PCM matches CLI exactly. Auto runs the Thinker on CPU and logs 2,270 Vulkan audio and speech projections for Q4_0 or 3,546 for Q8_0 across the two HTTP requests. Strict Vulkan CLI and server startup reject F32 Thinker KV and report the F16 requirement.

| Format | CLI and HTTP text | 24 kHz samples | CPU/Auto PCM rRMSE, batch / SSE |
| --- | --- | --- | --- |
| Q4_0 | `Iggy` | 17,280 | `4.78e-5` / `3.50e-5` |
| Q8_0 | `嗯嗯` | 35,520 | `2.56e-5` / `2.93e-5` |

Waveform comparisons pass the existing limits of `0.01` rRMSE, `0.9999` cosine and `0.01` max absolute error. The Q4_0 transcription differs from Q8_0. The independent Q4_0 audio checkpoints pass with worst rRMSE `4.16e-6`. The same-GGUF Thinker matches all 18 prompt IDs and the three greedy predictions for `Iggy`, with maximum logits rRMSE `6.56e-6` against `0.03`. Switching the audio embeddings in that reference changes the first prediction from ID 40 to 106287 for either Thinker. With the Q4_0 Thinker fixed, exchanging the encoder output changes the selected token while holding either projector fixed. This isolates the prompt-end difference to the encoder's quantized weights for the fixture. The sampled Q4_0 weight export check also passes its existing `0.15` gate, with maximum per-tensor rRMSE `0.13960`. [Entrypoint receipts](#coverage-matrix) · [Crossover](#2026-12-01-audio-encoder-and-projector-activations)

Using Q4_0 Thinker with Q8_0 audio, Talker and Code2Wav, CPU and Auto each return `嗯嗯` and generate 37 speech tokens and 35,520 PCM samples through CLI, HTTP batch and SSE. Each policy's PCM matches the all-Q8_0 run exactly. The CPU and Auto batch and SSE comparisons pass with worst rRMSE `2.93e-5`. The CLI and server startup both use `--max-tokens 3` to set the same 128-token speech limit. The first mixed probe used Q4_0 synthesis and a server started with the default 512-token limit. It hit the CLI and server limits at 128 and 512 tokens, respectively, before the targeted matched-budget replay. [Mixed-format receipts](#coverage-matrix)

### 2026-12-02 Source FP8 activation calibration

The CPU replay verifies 21 files from the pinned ModelScope release. It streams the original channel-scaled E4M3FN weights into Transformers 4.57.6. The same 15-token prompt and seven teacher tokens run in two batch rows. One row keeps F32 activations and the other applies the released vLLM per-token FP8 round trip to the 448 compressed linears. Both use F32 attention and accumulation. All eight greedy IDs agree across the two source rows and the existing Q8_0 weight-only reference. [vLLM quantizer](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/quantization/w8a8/fp8/common.cu#L138-L177)

| Comparison | Worst logit rRMSE | Minimum cosine |
| --- | --- | --- |
| Source with dynamic FP8 activations vs source with F32 activations | `0.10546` | `0.994733` |
| Q8_0 export vs source with F32 activations | `0.02710` | `0.999633` |
| Q8_0 export vs source with dynamic FP8 activations | `0.11615` | `0.993357` |

The two source rows take 48.81 s in a single four-thread full-prefix forward including weight reads. The metrics measure effects of activation rounding and weight export. The same-GGUF Rust implementation comparison has worst rRMSE `8.24e-6` against its `0.03` limit. Native FP8 GPU execution remains open. [Reproduction](README.md) · [Thinker receipts](#numerical-evidence)

### 2026-12-03 Source FP8 prototype

The M3 Max CPU prototype reads the original E4M3FN weights and channel scales, applies per-token activation rounding and accumulates in F32. It uses F32 KV and four threads. For the pinned 15-token prompt and eight greedy predictions, the Rust prototype matches every greedy ID. Both Transformers 4.57.6 references pass only the prefill logit row at the original block tolerances (rRMSE ≤ 0.03 and cosine ≥ 0.999). The first decode row fails. [Per-step results](#2026-12-03-source-fp8-prototype)

| Comparison | Worst logit rRMSE | Minimum cosine |
| --- | ---: | ---: |
| Rust prototype vs cached FP8-rounding reference | 0.0991216 | 0.9950816 |
| Rust prototype vs full-prefix FP8-rounding reference | 0.1238124 | 0.9949269 |
| PyTorch cached vs full-prefix, FP8 activation round trip | 0.1162998 | 0.9946972 |
| PyTorch cached vs full-prefix, F32 activations | 7.2939e-6 | 0.999999999974 |

At layer 0, the Q/K projections agree within `1.16e-6` rRMSE on the same input. With independent attention context, the FFN down output differs by `4.01e-3` rRMSE. Supplying the captured Rust context to the reference reduces this to `1.36e-4`. That substitution changes 3,091 of the 76,800 activation codes before gate/up. The release declares BF16 compute. Casting the first weighted RMSNorm output to BF16 as in the pinned vLLM kernel changes 1,324 codes. The reference covers FP8 activation rounding in PyTorch F32. Released BF16 execution and native FP8 device GEMM still require independent validation. Strict MoltenVK with F16 KV rejects the prototype's `F8E4M3Fn` weight format. [FP8 receipts](#2026-12-03-source-fp8-prototype) · [vLLM RMSNorm](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/layernorm_kernels.cu#L90-L95)

#### Native FP8 dependencies (layer 2)

The pinned Thinker checkpoint stores symmetric E4M3FN weights with one static scale per output channel and uses dynamic symmetric activation scales per input token. The converter currently applies the weight scales at export. The available GGUF tensor types and prepared linear modes cannot carry both parts of this contract into inference.

1. The GGUF loader and converter need a representation for E4M3FN bytes and their channel scales, with shape and scale validation at load time.
2. The shared CPU linear kernels need per-row E4M3FN activation quantization, multiplication with both scales and F32 accumulation. Validate the rounding and scale handling against the pinned FP8 reference before using those kernels for the Thinker.
3. The shared Vulkan linear and resident decoder paths then need matching device kernels and capability dispatch. MoltenVK on the M3 Max reports F16 support and no shader float8 support. Compare a device implementation with the same weights and reference before enabling strict Vulkan or Auto offload.

### 2026-12-03 Q8_0 still-image alignment and HTTP usage

The M3 Max and MoltenVK 1.4.2 replay uses a 32×32 red PNG, Q8_0 Thinker, the lossless F32 vision GGUF, F16 KV, four threads and greedy decoding. The 256-token context and 64-token prefill batch split the 82-token prompt into 64 and 18 rows.

The SHA256 values for the image, Thinker and vision projector are `68eb562430b8508f014985a342ffc9f43e30a0f13577658c86260df838785d6c`, `737ca0a194dc842c3a917caa47591953735b98640a8aad56fcac1b12bc156b09` and `38c73644e80b490e5d2ab1669cb0202d97f570f14f9bd8d70166145f411400a0`.

```sh
target/release-fast/rust-model-inference --compute vulkan --kv-cache f16 \
  --threads 4 --max-context 256 --prefill-batch-size 64 \
  --model "$MODELS/thinker-Q8_0.gguf" --mmproj "$MODELS/vision-lossless-mmproj-F32.gguf" \
  --image red.png --prompt 'Describe this image in one short sentence.' \
  --temperature 0 --max-tokens 3
```

CPU build `1195bd0b7` matches all 82 prompt IDs and all three greedy IDs `[785, 2168, 374]` against the independent same-GGUF Transformers 4.57.6 reference. Thinker logits have worst rRMSE `3.46e-4` at the existing `0.03` gate and minimum cosine `0.999999964` at the `0.999` gate. The independent full-prefix Thinker forward takes 111.91 s.

With the same CPU weights and KV format, the single and grouped image JEV fixtures compare candidate probabilities between CLI and HTTP. They use separate prompts from the independent generation fixture and have no independent scoring oracle. The historical rounded-activation raw-logit failure remains recorded in the [Thinker table](#numerical-evidence).

Both CPU and strict Vulkan pass all 32 vision checkpoints against Transformers. Worst vision rRMSE is `4.70e-5` on CPU and `4.43e-5` on Vulkan against `0.001`. The first CPU-to-Vulkan difference occurs at vision block 0 with rRMSE `1.26e-7`. The projected rows differ by `8.66e-6`. The vision path uses CPU F32 projections with Vulkan attention. The reported vision times are 20.759 s on the traced CPU run, 3.125 s on the stock Vulkan run and 0.448 s for the Transformers vision forward.

The stock strict Vulkan CLI returns `The image is` in 214.13 s including startup and reports four resident decoder calls. In the separate stock `RMI_MODEL_CONTRACT=1` probe, the 64+18 prefill and three incremental comparisons use the same embedded input on CPU and Vulkan. The three compared greedy decisions agree. Maximum relative L2 is `2.66e-4` for logits and `7.14e-4` for KV against `0.05`. The diagnostic run stops after those comparisons. [Vision and decoder receipts](#coverage-matrix)

HTTP build `2788558e` returned `The image is` with 19 input tokens despite processing all 82 rows. Build `767a3123` reuses the expanded count from model preflight. `/v1/chat/completions` batch and SSE with `stream_options.include_usage=true` each return `The image is`, 82 input tokens and 3 output tokens. `/v1/messages/count_tokens` returns 82 for the same PNG and prompt. An output budget of 175 yields HTTP 400 before streaming because the request would need 257 tokens. Single, `block_choice` and `multi_select` HTTP scoring all select Red. The HTTP server records 17 resident Vulkan decoder calls. The matching strict Vulkan CLI single and `block_choice` runs each record three resident decoder calls and the same probabilities as HTTP. The merged CLI and server reject strict Vulkan with F32 KV and report the F16 KV requirement. [HTTP and CLI receipts](#coverage-matrix)

The still-image Oracle now selects ordered vision checkpoints from a combined image/text trace. The HTTP API group passes 93 tests, the text runtime group passes 11, and the Python reference and converter suites pass 77. After merging upstream `0d26e398d`, the full Vulkan library suite has 2,187 passes, 322 ignored tests and eight failures from the earlier failure set. Upstream moved the MT19937 test from the Z-Image module to `core::rng`. The prior Pivo failure passes in this run. A separate Qwen3-0.6B Q4_0 HTTP replay preserves 23 prompt IDs, one generated ID and the hashes of all 24 logit rows across the merge. All 227 shader manifest entries validate. The local shader rebuild comparison reports the same Nemotron MoE SPIR-V difference on the merge parent and the merged tree. [Library baseline](#2026-12-02-stacked-realtime-camera-frames)

Merged build `c74f1372` also runs the strict Vulkan camera and speech replay with Q4_0 Thinker/audio and the lossless F32 vision projector. Its HTTP count-token request returns 82. A WebSocket audio append carrying an empty frame, a red PNG and a blue PNG produces the transcript `红`, 12,480 PCM16 samples at 24 kHz and a playback acknowledgement. The PCM hash matches the earlier M3 Max replay. First PCM arrives after 149.54 s and the server logs five resident Vulkan decoder calls. [Camera receipt](#2026-12-02-native-websocket-and-silero)

On the same merged build, default Auto returns `The image is` in the Q8_0 CLI, HTTP batch and SSE. Batch and SSE report 82 input tokens and 3 output tokens, count_tokens returns 82, and an output budget of 175 returns HTTP 400. The M3 Max lacks shaderFloat64, so default Auto uses the CPU Thinker. The CLI logs four CPU decoder calls and takes 96.75 s including startup. The two HTTP requests log eight CPU decoder calls and take 82.19 s and 81.02 s. [Auto receipts](#coverage-matrix)

With `RMI_GPU_PRECISION=fast`, the same Auto request returns the same text and usage via four resident Vulkan decoder calls in CLI and eight across HTTP batch and SSE. CLI takes 84.52 s including startup. Batch and SSE take 124.38 s and 124.48 s on the local runner. [Auto device receipts](#coverage-matrix)

The strict Vulkan `--jev-multi` replay pairs Red/Blue and Solid/Patterned. A matching request to `/v1/jev/image_grouped` uses the generated group labels `pair_1` and `pair_2`. With a 384-token context and 64-token prefill batch, both entrypoints choose A (Red) and C (Solid). Both probability vectors agree exactly within the existing `1e-7` comparison. The CLI and server each record three resident Vulkan decoder calls. CLI takes 232.56 s including startup, and the HTTP request takes 147.79 s. [Grouped scoring receipts](#coverage-matrix)

The post-review M3 Max build imports a red PNG on both CLI and HTTP using Q4_0 Thinker, lossless F32 vision, F16 KV, strict Vulkan and `RMI_GPU_PRECISION=fast`. The prompt asks for the dominant color in one word. Both return `red`, HTTP returns 200 with 88 prompt tokens, and each records three resident Thinker calls and 57 Vulkan submissions. The source directory also passes all 68 size and SHA256 checks for the fixed ModelScope revision. [ModelScope manifest](modelscope-files.json)

### 2026-12-03 Bounded HiFT streaming

The M3 Max replay uses F32 HiFT, four threads and the same committed mel and excitation noise on both paths. The full-history version fails the regression when it retains 80 frames. Build `4db6b5bf` retains at most 72 mel frames, including the nonfinal lookahead, and carries the F64 harmonic phase. CPU, Auto and strict Vulkan each emit 49,920 samples for the 104-frame fixture. Each policy matches its full-prefix replay with waveform rRMSE 0 at the existing 0.01 gate.

| Policy | Full-prefix HiFT | Bounded HiFT |
| --- | ---: | ---: |
| CPU | 30.748 s | 28.793 s |
| Auto | 3.087 s | 1.991 s |
| Strict Vulkan | 2.770 s | 1.686 s |

With the F32 Talker and Code2Wav, strict Vulkan `/v1/audio/speech` ends at the 96-token limit. Both servers emit ten PCM16 chunks with the same boundaries, 92,160 samples at 24 kHz and one done event. The PCM hashes match. HiFT processes 264 pitch rows instead of 1,011 and 5,304 first-stage rows instead of 7,800. The whole HTTP request takes 153.85 s against 150.06 s for the baseline on the shared host. Flow still recomputes its prefix. The short non-streaming CLI run for `你好。` preserves all 17,280 PCM16 samples. [Streaming receipts](#2026-12-03-bounded-hift-streaming) · [Timings](performance.json)

The Vulkan library suite has 2,188 passes, 323 ignored tests and the same eight failures as the merge baseline. The focused Sophon suite passes 41 tests. After merging upstream `1122e3bb`, all eight active F32 NEON tests pass locally. The merged library run has 2,190 passes, 324 ignored tests and the same eight failure names. Build `c35cf594` repeats the strict Vulkan HiFT fixture and the HTTP SSE replay with the same 92,160 samples, chunk boundaries and PCM hash. [Baseline](#2026-12-03-q8_0-still-image-alignment-and-http-usage) · [Merged replay](#2026-12-03-bounded-hift-streaming)

### 2026-12-03 Q8_0 image and audio with F32 KV

The Q8_0 Thinker and matching audio GGUF use the lossless F32 vision projector, four threads, F32 KV and greedy decoding. The input is the 32×32 red PNG with 7,587 mono PCM16 samples at 16 kHz. CPU matches the independent Transformers and DuplexJev references across all 99 prompt IDs and both predicted IDs `[1151, 151645]`, including EOS. Worst Thinker logits rRMSE is `2.36e-5` at the `0.03` gate. All 32 vision checkpoints pass at `0.001`; the audio mel, encoder and projector pass with rRMSE `1.09e-6`, `5.66e-6` and `4.19e-6`.

CPU CLI, HTTP batch and SSE all emit token `1151` and return `red`. The single and `block_choice` JEV paths select Red, with zero CLI-to-HTTP difference. HTTP rejects malformed image data before SSE starts. The traced CLI takes 173.66 s including startup. The independent full-prefix Thinker reference takes 59.72 s. [Mixed-input receipts](#coverage-matrix)

Auto repeats all 99 input IDs and both predictions. The worst Thinker logits rRMSE is `2.31e-5`. Vision and audio projector rRMSE are at most `4.43e-5` and `5.09e-6`. The CLI and HTTP batch/SSE return `red`, and the CLI and HTTP single and grouped JEV probabilities match. CPU-to-Auto probability differences reach `1.20e-10` and `8.73e-11` for single and grouped scoring within the historical `1e-7` bound. The Auto server logs 712 Vulkan audio projection calls and 12 CPU Thinker calls. The merged strict Vulkan CLI and server reject F32 KV at startup and report the F16 requirement. [Auto and strict-startup receipts](#coverage-matrix)

### 2026-12-03 Q8_0 image and audio with F16 KV

The M3 Max replay keeps the same image, audio, weights and prompt, with F16 KV for the Thinker. The independent Transformers 4.57.6 reference and all three CLI policies match all 99 prompt IDs and both predictions `[1151, 151645]`, including EOS. The CLI emits `red`. Each policy passes 32 vision and three audio checkpoints. All errors below are relative RMSE.

| Policy | Thinker logits, worst of two | Vision, worst of 32 | Audio projector |
| --- | ---: | ---: | ---: |
| CPU, source `c35cf594` | `5.19e-4` | `4.70e-5` | `4.19e-6` |
| Default Auto, source `7c8efd97` | `4.09e-4` | `4.43e-5` | `5.09e-6` |
| Strict Vulkan, source `7c8efd97` | `3.02e-4` | `4.43e-5` | `5.09e-6` |

The Thinker gate remains `0.03` rRMSE and `0.999` cosine. Strict Vulkan records three resident decoder calls, 178 audio projection calls and 320 total submissions. Default Auto records three CPU decoder calls and 178 Vulkan audio projections. The traced CLI runs take 316.53 s on CPU, 291.21 s on Auto and 331.10 s on strict Vulkan, including startup on the shared runner. The independent Thinker forward takes 110.55 s. [Receipts](#coverage-matrix) · [Timings](performance.json)

CPU, Auto and strict Vulkan `/v1/audio/chat` batch and SSE produce `red` with token ID 1151. CLI and HTTP single and grouped JEV select Red with a probability difference of zero within each policy. All three servers return HTTP 400 for malformed image data. The Auto server logs 12 CPU decoder calls and 712 Vulkan audio projection calls across the four valid requests. Strict Vulkan logs 12 resident decoder calls and 712 Vulkan audio projection calls.

Relative to CPU, single JEV probabilities differ by at most `5.30e-8` in Auto and `4.98e-8` in strict Vulkan, within the historical `1e-7` limit. Grouped JEV probabilities differ by `1.19e-7` in both policies and fail that limit with the same selected option. macOS slept between the Auto SSE and single JEV response timestamps. The recorded request durations use the harness's monotonic clock.

The earlier Qwen3 resident path rejected active parity traces. With `qwen3.resident_logits` explicitly selected, it now records the first prediction after prefill and the subsequent predictions, including EOS, directly from the live device session. The Qwen3-0.6B Q4_0 control keeps its text, 19 prompt IDs and all 20 CPU logit hashes. Its two device checkpoints match CPU greedy IDs with worst relative RMSE `1.97e-7`. The strict Vulkan device session still rejects a CPU token-major trace request. All 78 converter and reference tests pass.

### 2026-12-03 Resident Vulkan with F32 KV

The Sophon Thinker adapter enables F32 KV in the shared Qwen3-VL resident decoder. The device writes unrounded F32 K/V and uses the existing F32 score, softmax and value kernels. The new device regression failed at the old F16 gate. It now passes three prompt rows and one continuation row, with F32 values in both shadow-cache planes. The ordinary Qwen3-0.6B Q4_0 F16-KV control preserves its prompt, output IDs and all four Vulkan logit hashes. Its F32-KV request still reports the F16 requirement. The shared dense and 44 Sophon and 15 realtime focused tests pass. [Receipts](#2026-12-03-resident-vulkan-with-f32-kv)

The Q4_0 text fixture uses four threads, a 15-token Chinese prompt, an eight-token greedy budget, 128 context and batch size 64. All three policies match 15 input IDs and all eight greedy IDs against one Transformers 4.57.6 full-prefix reference with the same GGUF, F32 activations and F32 KV. The gates are 0.03 rRMSE and 0.999 cosine. Auto used the fast tier through `RMI_GPU_PRECISION=fast` on M3 Max. CLI wall times include load and trace. The host was also converting weights during these runs. [Timings and artifact hashes](#2026-12-03-resident-vulkan-with-f32-kv)

| Policy | Logit rows | Worst rRMSE | CLI wall time | Vulkan submissions |
| --- | ---: | ---: | ---: | ---: |
| CPU | 8/8 | `6.47e-6` | 205.15 s | 0 |
| Auto fast | 8/8 | `6.55e-6` | 43.80 s | 70 |
| Strict Vulkan | 8/8 | `6.55e-6` | 90.96 s | 70 |

The independent forward takes 242.98 s. Strict Vulkan CLI, HTTP batch and SSE return the same text. Both HTTP responses report 15 prompt tokens and eight output tokens. CLI and HTTP single JEV select A with zero probability difference. The server records 18 resident Thinker calls and 150 cumulative Vulkan submissions across chat, SSE and JEV. [Entrypoint receipts](#2026-12-03-resident-vulkan-with-f32-kv)

For the 99-token image and audio fixture, the device matches both independent prediction IDs `1151` and `151645` with worst rRMSE `1.48e-5`. A separate 92-token fixture uses default media placement. Its CLI and HTTP batch both return `red` with emitted ID `1151`. In each process the Thinker runs two device prefill batches and one decode row, and the audio component records 178 Vulkan projections. [Mixed-input receipts](#2026-12-03-resident-vulkan-with-f32-kv)

The strict Vulkan Q8_0 replay uses the same GGUF SHA256 as the retained F32-KV reference. CLI, HTTP batch and HTTP SSE each match all 15 input IDs and eight prediction IDs and pass all eight numerical rows. Worst rRMSE is `8.21e-6` at the original 0.03 gate. Single JEV selects A in both entrypoints with zero probability difference. [Q8_0 receipts](#2026-12-03-resident-vulkan-with-f32-kv)

The F32-KV WebSocket replay uses Q4_0 Thinker/audio and F32 Talker, Code2Wav and VAD under strict Vulkan. With speculation disabled for this scenario, the client acknowledges 520 ms of the first reply, interrupts with a short interjection, then reconnects during the continuation. The server associates the new reply with the interrupted reply and retains its playback ledger. The first PCM event replays exactly with contiguous event sequences. The continuation and next turn generate 48,000 and 11,520 PCM samples at 24 kHz. The server records 29 resident Thinker calls. [Realtime receipt](#2026-12-03-resident-vulkan-with-f32-kv)

The local converter exports `thinker-Q5_K.gguf` from the pinned ModelScope shards. The new GGUF is 22,543,604,864 bytes with SHA256 `cdd44b141dc1bf97b68bd9c142f2cec9a72da2553798c44a5d3980cec0d72956`. The full-prefix reference uses this file, F32 activations and F32 KV. CPU, Auto fast and strict Vulkan each match all 15 prompt IDs and eight greedy IDs. Worst logit rRMSE is `8.66e-6` on CPU and `8.48e-6` on both device policies. Each device CLI records 70 Vulkan submissions. HTTP batch and SSE on strict Vulkan also pass all eight rows, and single JEV selects A with zero CLI-to-HTTP probability difference. The historical Q5_K runtime-QDQ failure stays in the earlier numerical results. [Q5_K receipts](#2026-12-03-resident-vulkan-with-f32-kv)

### 2026-12-04 Sequential local weight validation

Each temporary Thinker GGUF is converted from the pinned local ModelScope shards. The export verifier samples the first, middle and last matrix rows and all vectors. The independent same-file Transformers 4.57.6 reference then checks the 15-token Chinese prompt and eight greedy prediction rows with F32 KV. CLI, HTTP batch and SSE each capture their actual logits. After the receipts and traces are saved, the temporary GGUF is removed so the next format can reuse its disk space. [Export hashes, exact IDs and per-entrypoint metrics](#2026-12-04-sequential-local-weight-validation)

| Weight | CPU worst logit rRMSE | Auto fast worst logit rRMSE | Strict Vulkan worst logit rRMSE |
| --- | ---: | ---: | ---: |
| Q4_1 | `1.49e-5` | `1.51e-5` | `1.51e-5` |
| Q4_K | `1.23e-5` | `1.22e-5` | `1.22e-5` |
| Q6_K | `7.79e-6` | `7.37e-6` | `7.37e-6` |
| F16 | `1.79e-3` | — | — |
| BF16 | `2.15e-5` | — | — |

For each measured format, all 707 tensors meet the sampled export gate. Each tested policy passes all eight logits and greedy comparisons at all three text entrypoints under its existing format gates. Single JEV chooses A and agrees exactly within each policy across CLI and HTTP. The maximum CPU-to-device JEV probability differences for Q4_1, Q4_K and Q6_K are `9.02e-10`, `6.98e-10` and zero at the `1e-7` limit. These replay results use weight-only activations. Earlier runtime-QDQ failures are retained in the historical results. [Per-format receipts](#2026-12-04-sequential-local-weight-validation)

F16 and BF16 pass the logit gates of `0.005` rRMSE and `0.99998` cosine on CPU. Each export occupies 61.04 GiB, above the 51.84 GiB budget reported by MoltenVK. A full F32 export is projected at 122.07 GiB. The volume had about 88 GiB available at the follow-up disk check after cleanup.

Source `c8cad2f12` built the CLI and server for these runs. The text fixture uses the prompt `你好，请简短介绍自己。`, four threads, 128 context and a 64-row prefill batch. The [oracle commands](README.md#independent-thinker-oracle) reproduce the same-GGUF comparison.

| Temporary Thinker export | SHA256 |
| --- | --- |
| Q4_1 | `69d89a88001808199329f22e25618c43d4411116152a150799b3fe95adead249` |
| Q4_K | `0af317c6b64157561864e98eca692f0154b4f6450473349b89ddf8099f7440f5` |
| Q6_K | `8528cef05482e6ad5f2b7893d0615547f10abc4c61389d2d9334a7440e519627` |
| F16 | `76809cff1da05f0fbab12fe69d9898214855fa03fb6b39162909f92fffa3a0fa` |
| BF16 | `3ea79a320ec315ac0fbef4225ba7bfc9cee1a6a75dc7320f9c852fc07bbb57c7` |

### 2026-12-05 Vulkan fast RMSNorm regression and Sophon opt-in

On Apple M3 Max / MoltenVK, each width uses the same 33 inputs, scale weights and epsilon against the CPU reference. The test selects `GpuPrecision::Fast`, which exercises the shared F32 reduction used by devices without shaderFloat64. The existing relative L2 limit is `1e-3`.

| Width | Default relative L2 | Compensated division relative L2 | Default max abs |
| ---: | ---: | ---: | ---: |
| 1024 | 0 | 0 | 0 |
| 2560 | `4.65e-8` | 0 | `9.54e-7` |
| 3072 | `4.60e-8` | 0 | `9.54e-7` |
| 3584 | `5.27e-8` | 0 | `9.54e-7` |

The width-5120 rounding fixture hits eight changed Q8 codes on row 1 with the default shader. The compensated shader matches all three CPU output rows and their Q8 codes.

On Qwen3.5-4B Q4_0, applying compensation globally changed 30 of 31 Vulkan logit rows. The maximum rRMSE against the upstream shader was `0.05067` across prefill and decode, and `0.02689` at the eight sampling positions. All eight greedy IDs matched. This comparison changes only the shader in the build and uses the same weights, prompt, F16 KV and fast tier.

The shared default shader is byte-identical to upstream `18290ff32` with SHA256 `c7a9a9551b7c1c96181daa12aaff9979e4d1ecc696e735096a205621be19d5f4`. The validated Sophon Thinker adapter enables the compensated F32 variant for its resident session. It retains the setting as the prefill arena grows. The aligned F64 tier keeps its existing shader.

With the restored default, the Qwen3.5-4B Q4_0 replay matches all 7,697,920 logit values bit for bit across its 31 rows. Both builds execute the resident Vulkan decoder. The GGUF SHA256 is `298fcb5fe7a77ccc79745ae24751560c5ac56874caff4bb39b1f2055bd72b8bb`. The replay uses four threads, F16 KV, 128 context, a 16-row prefill batch and eight greedy tokens. The prompt is `Answer in one sentence: why does the sky look blue?`.

```sh
cargo test --locked --profile release-fast --features vulkan --lib rms_norm_fast_tier_stays_close_to_the_cpu -- --ignored --nocapture
cargo test --locked --profile release-fast --features vulkan --lib rms_norm_non_power_of_two_preserves_quantization -- --ignored --nocapture
```
