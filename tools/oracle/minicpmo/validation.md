# MiniCPM-o 4.5 / 5.5 validation

**Experimental** · Measured 2026-12-26–27, rechecked 2026-12-29 · Apple M3 Max, macOS 27.3 arm64, 8 compute threads, 512 token context unless noted. [File hashes](pins.json) · [Reproduction](README.md) · [CLI and HTTP examples](../../../docs/develop/MINICPMO.md) · [Timings](performance.json).

## MiniCPM-o 5.5

**Experimental** · Measured 2027-01-01 · Apple M3 Max, macOS 27.3 arm64, 8 compute threads, 512 token context unless noted. The only downloaded and exercised language precision is Q4_K_M. File hashes and ModelScope revisions are in [pins.json](pins.json); the language file is `MiniCPM-o-5_5-Q4_K_M.gguf` (21,166,323,776 bytes, SHA-256 `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`).

### Contract and components

- The language tower is `qwen35moe`: 40 blocks, width 2048, 256 experts with top-8 routing plus a shared expert, and a 248,168-row embedding matrix. Required special IDs are `<image>=248078`, `</image>=248079`, `<slice>=248088`, `</slice>=248089`, `<image_id>=248090`, `</image_id>=248091`, `<|audio_start|>=248070`, `<|audio|>=248096`, `<|audio_end|>=248071`, `<|im_start|>=248045`, `<|im_end|>=248046`, `<|tts_bos|>=248100`, `<|tts_eos|>=248101`, `<unit>=248094`, and `</unit>=248095`. The 5.5 tokenizer configuration has no 4.5 `bad_token_ids` mask.
- The vision projector declares `clip.projector_type=minicpmo5`, `clip.minicpmv_version=100046`, and `clip.vision.projection_dim=0`; the text width 2048 is inferred from `mm.down.weight`. The vision FFN up/down names are width-adaptive. The canvas M-RoPE implementation follows the official `mrope_canvas.py` contract (`structural_gap`, `compute_llm_grid`, endpoint-inclusive `linspace().round()`, halo, row separators, and image IDs); Rust uses `[t,t,t,0]` with `interleaved_mrope=true`.
- Offline audio follows the official `audio_chunk_length=1.0` contract (50-frame chunked attention). The streaming `AudioStream` path uses full attention, matching the official streaming contract. The audio projector currently runs on the CPU. This is intentionally not described as value-identical to llama.cpp-omni, whose audio path uses full attention.
- TTS has `head_code.0.weight` shaped `[768, 6562]` and a `projector_semantic` 2048→768 with L2 normalization. The exported `projector_semantic_norm` weights are present but are not used by the official 5.5 configuration. The separate `tts/MiniCPM-o-5_5-projector-F16.gguf` is not loaded by the runtime.
- Token2Wav uses `causal_hift.gguf` (`general.architecture=causal_hift`) with `DELAY=8`, `HOP=480`, `F0_RIGHT=3`, `HARMONICS=9`, and a 3,840-sample zero prefix (`DELAY × HOP`) on the first non-final block.
- 5.5 has no `reference.gguf`. `Speech::validate` rejects an acoustic reference frontend for 5.5, and `--ref-audio` in duplex is language context only, not voice cloning.
- Streaming T2W follows the llama.cpp-omni O5 boundary: first-block force-flush threshold 10 (otherwise 28), no 3×4218 silence prefix, no `short_turn_pad`, and no seam notch. The default HF `cap_duplex.py` policy differs and was not used for this matrix.

### Fixed Oracle

The independent Oracle is OpenBMB/llama.cpp-omni at commit `de250a94fbeb31711891e702b12963002bf676a7`. Temporary instrumentation in `tools/omni` was kept outside this repository; the Rust tests consume fixed prompt IDs, logits and feature dumps. Discrete prompt/tokenizer checks are exact; floating and lossy feature checks use the metrics below.

| Boundary | Input / reference | Result |
|---|---|---|
| Prompt and greedy continuation | 26-token non-thinking prompt; same Q4_K_M weights | 26/26 prompt IDs; greedy `[17,11,220,18,11,220,20,11,220,22,11,220,16,16]` |
| Vision frame | 448×448 red tile, 8×8×2048 features | `max_abs=0.001180`, relative L2 `0.001116`, cosine `0.9999994` |
| Audio projection | 3.2 s 16 kHz mono fixture, 32×2048 features | `max_abs=0.000342`, relative L2 `0.000187`, cosine `1.0000000` |

The audio fixture must match the exported oracle length. A 3.12 s recording produced 31 pooled rows and was correctly rejected against the 32-row `o55-audio-py32.f32` dump; the 3.2 s `o55-question16-32.wav` fixture produced 32 rows and passed. This is a fixture-length check, not an implementation divergence.

### CLI matrix

The latest `release-fast` build with `--features vulkan` was run with Q4_K_M, eight threads, context 512, and F32 KV unless stated. Timings are single-process wall times including startup and device initialization; they are not a latency guarantee.

| Capability | CPU | Auto | Vulkan | Observed result |
|---|---:|---:|---:|---|
| Text | 17.93 s | 68.90 s | 118.57 s | Five primes; CPU prints one line, F32 GPU prints a numbered list |
| Image | 27.25 s | 48.66 s | 100.77 s | `Red` |
| Audio transcription | 10.64 s | 61.88 s | 112.95 s | `你好，请用一句话介绍一下你自己。` |
| TTS, 96-code budget | 27.74 s / 178,604 B | 62.67 s / 145,964 B | 67.50 s / 145,964 B | 24 kHz mono WAV |
| Duplex, 4 s input | 22.98 s | 59.66 s | 71.24 s | `listen,listen,listen,speak`; CPU text `你好，我是`, GPU text `你好，我` |
| Duplex with 448×448 frame | 39.36 s | 54.74 s | 88.22 s | Same four actions; CPU text `你好，我是`, GPU text `你好，我` |
| JEV text, CPU | 18.33 s | — | — | `A:1.0000` |
| JEV image, CPU | 28.73 s | — | — | `A:0.9999987` (earlier three-backend smoke selected A on all three) |

F16 language KV was also exercised on all three policies. Text remained correct (`2、3、5、7、11`), with CPU/Auto/Vulkan times 4.79/56.31/115.27 s. Duplex remained `listen,listen,listen,speak`; CPU/Auto/Vulkan times were 12.80/66.63/67.40 s and all three produced `你好，我`. The F32 CPU duplex text differs from F16 CPU (`你好，我是` vs `你好，我`), demonstrating that `--kv-cache f16` reaches the 5.5 session rather than being silently ignored.

### Device MoE and strict-Vulkan state pass

After the Q4_K/Q6_K MoE and strict-Vulkan state work, a 26-token prompt plus one decode step on the same Q4_K_M file with `RMI_COMPUTE_TRACE=1` reported `backend=Vulkan`, `device_upload_fallbacks=0`, and 735 static uploads (20,869,450,944 bytes). The routed experts now use the prepared K-quant all-slots path instead of host routing. Submissions fell from 1,056 prefill / +42 per decode token to 17 prefill / +3 per decode token; `host_read_bytes` fell from +90,334,788 bytes per decode token to +1,000,868 bytes. A 14-token run still produced `2, 3, 5, 7, 11`; the red-image and Mandarin-audio smoke cases still returned `Red` and `你好，请用一句话介绍一下你自己。`, and Vulkan duplex returned `你好，我是`. The media paths still report `backend=partial` for their vision/audio components. Absolute timings from this run were taken under concurrent host load, so the counters and output are the reproducible evidence.

### Same-load CPU, Vulkan and reference comparison

On 2027-01-01 we ran three rotated rounds on the same Apple M3 Max, with the same Q4_K_M file, 8 threads, context 512, F16 KV, and the same 26-token prompt. The desktop was active, so the 1-minute load average ranged from 4.54 to 12.2; each round alternated the runtimes and the table reports medians. Rust prefill/decode numbers came from the normal `Runtime55` path with timing-only instrumentation (removed before commit). The reference used OpenBMB/llama.cpp-omni at `de250a94fbeb31711891e702b12963002bf676a7`: `llama-completion --perf --no-warmup` for CPU/Metal and `llama-omni-cli --no-tts --o5` for the official omni CLI.

The first table is the pre-optimization baseline; it remains here for comparison.

| Runtime | Wall median (s) | Prefill (s) | Decode (s / runs) | Decode tok/s |
|---|---:|---:|---:|---:|
| Rust CPU | 4.880 | 2.800 | 1.732 / 13 | 7.51 |
| Rust Auto | 17.805 | 2.986 | 2.334 / 13 | 5.57 |
| Rust Vulkan | 28.123 | 5.581 | 2.269 / 13 | 5.73 |
| llama.cpp-omni CPU (`-ngl 0`) | 24.373 | 1.610 | 0.713 / 13 | 18.24 |
| llama.cpp-omni Metal (`-ngl 99`) | 10.738 | 0.104 | 0.196 / 13 | 66.31 |
| official `llama-omni-cli` Metal (`--no-tts`) | 10.766 | 0.149 | 0.209 / 15 | 71.62 |

Wall time is not the compute comparison: Rust uses an mmap loader while the reference loads the model and tears it down differently, and `llama-omni-cli` also initializes the audio sidecar. For example, Rust CPU's 4.88 s wall is shorter than the reference Metal wall, yet its post-load prefill/decode is much slower. The official `llama-omni-cli` run reports 15 eval runs because it generates the 14-token answer followed by EOS; `llama-completion -n 14` reports 13 decode runs.

The baseline's CPU gap was primarily a dispatch-mode mistake, not a missing SIMD kernel: `Qwen35Config::reference_arithmetic()` defaulted every `qwen35moe` model to scalar reference arithmetic, so the Q4_K dot product ran as `vec_dot_q4k_q8k_scalar` unless `RMI_QWEN35_MOE_SIMD=1` was set. MiniCPM-o 5.5 now opts into native SIMD/Vulkan arithmetic at load time; Sage A15 keeps its bit-exact reference default, and `RMI_SCALAR=1` still forces scalar mode. The follow-up also batches CPU MoE projections, enables the Vulkan Q4_K cooperative direct kernel by default, imports eligible read-only GGUF pages on Apple unified memory, and reuses the resident `DecoderCache` session.

The post-optimization three-round run used the same host, Q4_K_M file, 8 threads, 512 context, F16 KV, and prompt. The desktop load was volatile (1-minute load average roughly 20–55), so the table reports medians of the stable rounds; wall time still includes teardown and is not the inference metric.

| Runtime | Wall median (s) | Prefill (s) | Decode (s / runs) | Decode tok/s |
|---|---:|---:|---:|---:|
| Rust CPU | 1.601 | 0.721 | 0.530 / 13 | 24.53 |
| Rust Auto | 15.419 | 2.258 | 2.368 / 13 | 5.49 |
| Rust Vulkan | 5.407 | 2.262 | 2.283 / 13 | 5.69 |
| llama.cpp CPU (`-ngl 0`) | 31.981 | 1.771 | 0.830 / 13 | 15.66 |
| llama.cpp Metal (`-ngl 99`) | 2.656 | 0.118 | 0.216 / 13 | 60.19 |
| `llama-omni-cli` Metal (`--no-tts`, valid runs) | 2.679–4.682 | 0.163–0.171 | 0.236–0.244 / 15 | ~61 |

Rust CPU is now 2.46x faster than llama.cpp CPU at prefill and 1.57x faster at decode; against Metal it is 6.1x slower at prefill and 2.45x slower at decode. Rust Vulkan is 19.2x slower than Metal at prefill and 10.6x slower at decode, and is 1.28x/2.75x slower than llama.cpp CPU; on this host Rust CPU is also 3.14x/4.31x faster than Rust Vulkan. The Auto wall median includes the two cold-page-cache session initializations (10.3 s median); its single warm-cache round took 5.400 s. One `llama-omni-cli` round in the same run used a 12-token prompt instead of the 26-token fixture and was excluded; its remaining rounds still generated the exact 14-token answer plus EOS. These numbers are for Q4_K_M only; Q8_0, F16 and BF16 5.5 language weights were not available.

`RMI_COMPUTE_TRACE=1` on the same 26-token prompt reports `backend=Vulkan`, `device_upload_fallbacks=0`, 464 static uploads and 96,784,960 uploaded bytes. The pre-import path reported 735 static uploads and 20,869,450,944 bytes, with a 14.772 s warm-up session initialization; the imported path reports 0.435 s warm-up and 0.003 s request-session initialization. The image path still uploads its 1.1 GB vision projector (2.28 GB total uploads in the image smoke) and the audio path its projector (720 MB); those media components remain mixed execution. A cold page cache can still make the first Auto run pay file I/O: repeated warm runs after the same model was touched were 0.44–0.50 s, while a run after a large unrelated model load reached 10–17 s. The import changes where the bytes live, not the disk read cost.

`Runtime55` leases a resident Qwen3.5 device session through `DecoderCache`: strict Vulkan warms and caches the session during startup and reuses it for the request (`decoder_reused=true`), while Auto caches after its first request. The CPU MoE batch path and Vulkan cooperative direct kernel now carry the compute cost; the remaining Vulkan gap is the Q4_K/Q6_K MoE all-slots kernel on MoltenVK, not an operator fallback.

A 320-token context test with 12 seconds of frame-bearing input completed successfully after exercising the 5.5 history eviction/replay path. A 256-token context fails at session setup because the duplex prefix reserves 256 tokens for units; this is an explicit capacity error, not a fallback.

### Re-run on an NVIDIA shared-memory machine (2027-01-02)

The 5.5 numbers above were taken on an Apple M3 Max (MoltenVK). This section
records a re-run on an NVIDIA shared-memory machine (aarch64, integrated GPU,
unified memory, driver 580.173.02) with the same Q4_K_M weights, because the
device path behaves differently there: there is no
`VK_EXT_external_memory_host` import to lean on, and the command buffer is
split differently.

Weights: ModelScope `OpenBMB/MiniCPM-o-5_5-GGUF` at revision
`71d5672675cf656431ee4866001a28cf3b3e605d`; the language file is
21 166 323 776 bytes, the size the table above records. The vision, audio,
TTS and token2wav components came from the same revision.

**The device path is slower than the CPU here too, and the reason is the
dispatch count.** A decode token records about twenty-two dispatches per
layer (880 for the forty layers), and the whole token is one or a few
submissions:

| Measurement (88-token prompt, warm page cache, 8 threads, context 1024) | Value |
| --- | ---: |
| Rust CPU, per token | 0.0340 s (29.5 tok/s) |
| Rust Vulkan, 16-dispatch limit (before) | 0.1052 s (9.5 tok/s) |
| Rust Vulkan, 512-dispatch limit (after) | 0.0822-0.0866 s (11.5-12.2 tok/s) |
| Rust Vulkan, startup to the first token | 5.4 s |
| Rust CPU, startup to the first token | 1.5 s |

The submit trace (`RUST_GPU_SUBMIT_TRACE=1`) puts the time where it belongs:
of 2 805 ms of submission wall-clock, 17.8 ms is the queue submit, 16.0 ms
the command-buffer reset and **2 783 ms is the device executing** (99 %);
`wait_idle` is zero, so the device is never idle waiting for the host.

**The dispatch limit is per device.** The 16-dispatch limit exists because
Meteor Lake's driver drops the tail of a long command buffer. On this host
it split every token into 41 submissions, and each submission drained the
pipeline. The limit is now 512 for the devices whose driver honours a long
buffer (Apple M* and NVIDIA): the same run submits 159 times for 48 tokens
instead of 999, the answers are **bit for bit the same**, and the decode goes
from 9.5 to 11.5-12.2 tokens per second (two runs of the same measurement
differ by about five per cent; the clock on this host moves). The per-layer diagnostic
(`RMI_QWEN35_LAYER_TRACE=1`) shows the layer cost itself: 22 dispatches and
2 051-3 123 us per layer (median 2 465 us).

**Where the per-layer time goes** (probes in `src/vulkan/ops/bandwidth.rs`,
same device, decode shape):

| Probe | rows=1 | rows=8 |
| --- | ---: | ---: |
| Recurrent SSM update (32 value heads, 128-wide head) | 218-269 us | 615-767 us |
| Experts, Q4_K, all-slots (2 048 -> 512) | 158-211 us | 927 us |
| Experts, Q6_K, all-slots (512 -> 2 048) | 228-274 us | 1 094 us |
| Dense Q4_K projection (2 048 -> 2 048), with the barrier | 35.4-38.4 us | -- |
| The same projection, without the barrier | 23.4-24.9 us | -- |
| Dense Q6_K projection (2 048 -> 2 048), with the barrier | 44.4-70.9 us | -- |
| The same projection, without the barrier | 25.0-51.1 us | -- |

Three things fall out of it.

The **Q6_K all-slots path does work at rows=1** and is the faster of the
two expert kernels there (228-274 us against 309-316 us for the per-slot
path); the probe used to skip that combination, so this repository had
never measured the kernel the decode path actually uses.

The **barrier after every dispatch is the price of the dispatch**. The
operator arena puts a device-wide memory barrier after each dispatch, so
two dispatches never overlap. The same Q4_K projection costs 35.4-38.4 us
with that barrier and 23.4-24.9 us without it -- the barrier is about
1.5x of the dispatch (Q6_K: 1.4x-1.8x, noisier). A decode token records
about 880 dispatches, so that is roughly 13 ms of the 86.6 ms a token
takes.

The **arena size is not part of it**, and the first measurement said
otherwise. A sequential measurement put the same dispatch at 63.3 us on a
16 MiB arena and 104.0 us on a 256 MiB one, which reads as "the barrier is
global, so a bigger arena costs more". It does not reproduce: measured
round by round, with every arena built once, the fastest sample on a
16 MiB arena is 35.6 us and on a 1 024 MiB arena 35.7 us -- the same
number, at sixty-four times the size. The barrier is a `vk::MemoryBarrier`
-- it has no buffer range, so it cannot cost more because the buffer it
guards is bigger. What the sequential measurement saw was the device's
clock: the minimum is stable, the median moves between 70 and 120 us, so a
size measured after a size looks like a difference between them.

**The probes need `--test-threads=1`.** They are `#[ignore]`d, and a
filtered run still runs the selected tests in parallel: four probes at
once on this host measure each other (the recurrent update comes out at
554 us instead of 244 us). One probe at a time, and the numbers above
reproduce.

**The file-backed weight import does not port.** The Apple path imports the
read-only GGUF pages into the device instead of uploading them (20.87 GB ->
96.78 MB, warm-up 14.7 s -> 0.44 s). The NVIDIA driver does expose
`VK_EXT_external_memory_host`, but importing the pages there fails with
"Out of GPU memory", so this host keeps the upload and pays the 5.4 s
startup. The Apple-only gate is therefore right, and this run records why.

**The direct cooperative kernel wins here too.** `RMI_VULKAN_KQUANT_COOPERATIVE_DIRECT=0`
(staged) took 15.43 s for the same 88 tokens and `=1` (direct) took 12.18 s,
with bit-identical answers -- so the default that the Apple measurement
turned on is also the right one on this host, even though the isolated
kernel probe puts the staged kernel ahead on the wide decode shapes.

**The entries work.** CLI text (`前五个质数是：2、3、5、7、11。`), CLI image
(a red square, described as such), CLI audio (transcribed) and CLI TTS
(190 124 bytes of WAV on CPU, 124 844 on Vulkan) all answer under `cpu` and
`vulkan`. HTTP `/v1/chat/completions` answers the text and the image, and
`/v1/jev/image` chose "A" (red) with probability 0.9999982118606567 -- the
same choice the Apple run recorded at 0.9999985694885254, one ULP of
rounding apart. The official-runtime comparison was not re-run here: this
host's `.venv` does not carry the pinned transformers runtime, so the M4
numbers above remain the oracle evidence.

### HTTP and WebSocket smoke

The server was run on CPU with `--kv-cache f16` and the same Q4_K_M/vision/audio/TTS components. `POST /v1/chat/completions` returned `2, 3, 5, 7, 11` for text and `Red` for the red image; `/v1/video/chat` returned `Red`; `/v1/audio/chat` transcribed the Mandarin fixture; `output_audio:true` returned `Hello! How can I help you today` with 124,844 audio bytes and 61 speech codes; `/v1/audio/speech` returned a 32,684-byte RIFF WAV; `/v1/jev/image` chose A with probability `0.9999985695`. WebSocket `/v1/realtime` and `/v1/duplex` each produced four decisions (`listen,listen,listen,speak`), response text `你好，我`, two audio deltas, and a clean `session.closed`.

### Engineering and regression boundaries

- `cargo fmt --check`, `git diff --check`, `scripts/todo_audit.py --check`, and `scripts/default_audit.py --check` passed. `cargo metadata --locked --no-deps` still lists the existing two main binaries (`rust-model-inference` and `rust-model-server`) plus the pre-existing utility targets; no target was added or removed.
- Filtered release-fast tests after the performance changes: `qwen35::` 157 passed / 33 ignored; `minicpmo::` 29 passed / 13 ignored; `minicpmv::` 19 passed / 3 ignored; `qwen35moe_accepts_the_minicpmo5_projector` 1 passed. The two Apple hardware `file_weights` import tests passed. Qwen3.5-0.8B Q4_K_M produced identical CPU and Vulkan output. The three ignored 5.5 Oracle tests passed with the pinned files (`prompt_and_greedy_match_official_v55`, `vision_frame_matches_oracle_v55`, `audio_projection_matches_oracle_v55`).
- The full release-fast library run reported 2,716 passed, 231 ignored, and 3 failures in untouched bitwise tests (`ops::math::exp_exact`, `ops::math::tanh_exact`, and `ops::matmul::neon_tests`). Those failures are recorded as an unrelated baseline/environment boundary, not as passing coverage.
- The shared `minicpmv/vision.rs` fixes (vit-merger residual buffer sizing and writing `post_ln` back into `merged_out`) affect MiniCPM-V 4.7 as well. No 4.7 real weights were available in this checkout, so 4.7 was covered only by the filtered unit suite, not a real-weight regression.

### Scope and limitations

| Item | Implementation | Verification / limitation |
|---|---|---|
| Q4_K_M language + F16 vision/audio/TTS + `causal_hift` | Implemented | CLI CPU/Auto/Vulkan for text, image, video, audio, TTS, duplex and JEV text/image; HTTP and WebSocket smoke on CPU F16 |
| Q8_0 / F16 / BF16 language weights | Shared GGUF loader path | Not downloaded and not verified for 5.5; no quality or token comparison |
| Audio projector | CPU chunked offline / full-attention streaming | Official Python contract aligned; not claimed value-identical to llama.cpp-omni offline audio |
| Acoustic voice cloning | Not supported for 5.5 | No `reference.gguf`; `reference.gguf` is rejected; duplex `--ref-audio` is language context only |
| GPU media paths | Mixed execution | Strict Vulkan reports `backend=partial` for image/audio modes; audio projector and some media work stay on CPU |
| T2W policy | llama.cpp-omni O5 boundary | Differs from the default HF `cap_duplex.py` policy; waveform/RNG/flow are lossy and not bit-exact |
| Video frames | Overview-only, up to 8 frames | No slicing; a red clip is a smoke case, not temporal-reasoning validation |
| JEV | Text and image only | Audio/video JEV routes are not wired for 5.5 |
| Server GPU matrix | CLI covers CPU/Auto/Vulkan | HTTP and WebSocket smoke were run on CPU F16 only; no full server Auto/Vulkan sweep after the final patch |
| Duplex cancellation | Explicit `response.cancel` path not replayed | 5.5 `interrupt` closes the current unit; the cancellation transport boundary remains untested |

## Live GPU path

### Which measurements to compare

The [entry-point matrix](entrypoints.md) separates the following two runs. The later run is the reference for the resident implementation. The [historical speech measurements](#speech-voice-cloning-and-duplex) below use the earlier build.

| Run | Reading and spoken-reply PCM pairs | Speaker clips | Duplex clips and minimum margin |
|---|---:|---:|---|
| 2026-12-26, `74ee37e6` | 163 | 55 = 42 + 6 + 7 | 7 at 0.3754 |
| 2026-12-27, `ea99af22` | 168 = 84 outputs × 2 HTTP forms | 57 = 42 + 6 + 9 | 9 at 0.3584 |

The 240 transport pairs in the second run include the 168 above plus 48 KV and sampling checks, 12 question replays and 12 replays with extra inputs. The 108 offline checks are six configurations × (four modalities × two entry points × generation and scoring, plus two SSE responses).

The ten-second CLI device counters are also recorded in [performance.json](performance.json) under `device_counters`. Each process used eight threads, F32 KV, context 512 and seed 17. The static upload counter excludes host-visible file mappings. See [entry points](entrypoints.md#resident-speech-decoding) for the PCM lengths.

### Merge regression on 2026-12-29

The branch was merged with `main` at `9934c113` and retested with release-fast binaries. The six MiniCPM-o configurations (Q4_K_M / Q8_0 × CPU / Auto / Vulkan) passed 30 tests each, followed by four separate ignored hardware and mapped-weight tests. The CLI, HTTP, JEV and speech matrix passed all 234 checks across those configurations. The live matrix passed all 60 checks, including F32 and F16 KV, paced and unpaced WebSocket input, cancellation and rejected routes. The five K-quant transcription checks and the real-device short-projection test also passed.

The full library suite had the same failure names as unmodified `main` at the same commit, with 2,668 passed and 4 failed on CPU and 2,887 passed and 9 failed on Vulkan. The runtime binary passed its 10 tests and the server binary registered no tests. Baseline comparisons also covered the existing models affected by shared code. EdgeInstant matched 204 CLI, HTTP and JEV results, Qwen3 hidden rows and the DOTS speaker embedding were bitwise identical, and the Sophon audio encoder completed under all three compute policies.

The speech session needs both normalized rows for known continuations and the latest hidden row during generation. The previous projection path kept the KV cache on the host to obtain them. The resident Qwen3 decoder now exposes the final residual rows of a single prefill and the normalized last row. The caller splits long continuations into batches of 32. The last two control tokens of a duplex unit need no logits. A resident session includes them in the next prefill, counts them when evicting history and replaces them on interruption.

The MiniCPM-o model signature selects the Apple fast tier in Auto, file-backed projection bindings and the short Q8 kernel for speech, offline requests and scoring. Other Qwen3 models retain their previous defaults. The native Q8 kernel needs 32-lane subgroups with arithmetic and shuffle, a width divisible by 64 and at most 64 input rows. Each subgroup computes four columns and up to 16 rows. A pair of lanes shares two 34-byte blocks. The lanes exchange partial integer dots before applying the block scale, keeping the original F32 reduction order. Scaling the partial dots first was slightly faster in a prototype, but changed a decision with an image and reference voice. Q4_K uses a four-row kernel on batches larger than two. It skips entire workgroups outside the narrower K and V outputs in grouped projections. A trial that also grouped Q6_K in fours passed projection tests but raised the teacher-forced Q4_K_M TTS hidden error to 0.06560, above 0.05. Retaining pairs for Q6_K brought this back to 0.02870. Complete aligned read-only pages can be imported on Apple unified memory. Ineligible ranges use ordinary uploads.

Streaming Whisper runs both convolutions, 24 encoder layers and the projector in one submission per input second. CPU pooling provides ten rows. The speech renderer submits both Conformer rates together, runs the two guidance branches in one submission per Euler step and dispatches the HiFT residual blocks once per rate. Each voice keeps its own prompt and history. New keys, values and filter tails commit after readback so Auto can retry with host state. Voice preparation can overlap microphone processing. A reference prompt uses bidirectional attention, so the encoder processes all its rows at once, up to 500 Mel frames. The TTS decoder, speaker encoder, signal preparation, pitch, excitation, upsampling and inverse STFT retain CPU work.

When all 36 S3 block projections use F16 or F32, the two input convolutions, six bidirectional blocks with rotary embeddings and centered depthwise filters, and final projection run in one submission. BF16 and quantized matrices retain the per-projection path. A mixed fixture with only the last block's attention output changed to BF16 selected this path and matched 93/93 reference codes on all three policies.

### Alignment after the change

The optimized test profile on M3 Max passed 28 checks for each of two language files and three policies, including ten file-backed checks per combination. These use the original fixtures and tolerances below. The raw language target remains diagnostic. Errors are relative L2. Logits cover all 16 teacher-forced steps. The greedy run starts from text and computes its own language rows.

| Language | Policy | Raw language | Semantic | Fused input | TTS hidden | Logits | Greedy codes |
|---|---|---:|---:|---:|---:|---:|---|
| Q4_K_M | CPU | 0.09219 | 0.04650 | 0.001552 | 0.04139 | 0.01337 | 16/16 |
| Q4_K_M | Auto | 0.08736 | 0.04125 | 0.001377 | 0.02882 | 0.01232 | 16/16 |
| Q4_K_M | Vulkan | 0.08736 | 0.04125 | 0.001377 | 0.02870 | 0.01228 | 16/16 |
| Q8_0 | CPU | 0.04016 | 0.01748 | 0.000583 | 0.01838 | 0.005488 | split at 1 |
| Q8_0 | Auto | 0.03902 | 0.01532 | 0.000511 | 0.01114 | 0.004008 | 16/16 |
| Q8_0 | Vulkan | 0.03902 | 0.01532 | 0.000511 | 0.01106 | 0.004029 | 16/16 |

Q4_K_M raw hidden rows still exceed 0.05. On this Q8_0 probe both GPU policies now select 1490 at the first step. CPU still selects 770. With the reference language rows all six runs match 16/16 codes. Preserve the original first-divergence check for hardware and policies where those two codes exchange rank.

For a sensitivity check, rebuild [duplex.cpp](duplex.cpp) with only `conf.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED` added before creating the context. Run both versions with `--speech` and compare the four 4,096-element rows. The default reference enabled Flash Attention and reproduced the original rows. Switching it off kept the prompt IDs identical and moved the reference by 0.08612 on Q4_K_M and 0.03768 on Q8_0. Against the disabled setting, Q4_K_M measured 0.09353 on CPU and 0.08725 on both GPU policies. Q8_0 measured 0.03890 and 0.03774 respectively. The main comparison retains the default reference and the original target.

| Policy | Max Mel L2 over four chunks | Continuous 83,520-sample PCM L2 | First cloned Mel L2, F32 S3 |
|---|---:|---:|---:|
| CPU | 6.44e-7 | 0.001206 | 1.10e-6 |
| Auto | 4.64e-7 | 0.000813 | 1.04e-6 |
| Vulkan | 4.61e-7 | 0.001862 | 1.06e-6 |

Both device policies produced ten Whisper rows per second. Relative L2 was 2.48e-6 for two seconds and 2.43e-6 for 31 seconds, covering waveform eviction and the 30-second attention reset. The fixed-noise waveform comparison isolates acoustic drift from the different code sequences possible during sampling.

The offline Whisper path reuses the same convolutions and 24 encoder blocks. It recomputes each layer’s KV for the clip and attends in 50-row windows, including a final partial window. Against the [independent CPU reference](audio.py), inputs of 1,600, 16,001, 17,413 and 480,000 samples produced exactly 1, 10, 11 and 300 pooled rows. The maximum relative L2 was 3.68e-6 for Vulkan and Auto, and 8.45e-4 for CPU. The 37-row transcription fixture measured 2.54e-6 on both device policies.

After patch extraction, the 27 SigLIP blocks and the 64-query resampler share one submission per tile. Against the independent red-tile fixture, the final rows had relative L2 of 0.005719 on Vulkan and 0.005763 on CPU. In a Q4_K_M image CLI probe, moving the resampler into that submission reduced the process total from 25 submissions to 19. Static uploads fell from 405,460,032 to 228,250,688 bytes and reads to the host from 92,529,868 to 35,382,476 bytes. Both runs already used the resident language and vision paths.

The speaker and S3 probe and the first cloned chunk were also checked with each BF16, F16, Q8_0, Q6_K, Q5_K and Q4_K S3 export. Across seven formats and three policies all 93 ternary codes agreed with the matching ONNX reference. The largest first-chunk Mel error was 1.28e-6. The 8,000-, 17,023- and 160,000-sample probes all passed on all three policies, with a maximum first-chunk error of 2.13e-6.

On the ten-second reference test, preparing the cloned prompt and comparing its next chunk, including the separate frontend test, took 729 cumulative Vulkan submissions with a 27-code batch limit, 94 with full-length batches, and 18 after grouping S3. In the last two runs, static uploads dropped from 988,390,464 to 1,336,384 bytes, the tracked allocation peak remained 779,419,824 bytes and 250/250 codes matched. The grouped projection's pre-quantization error was 6.41e-6. These counters exclude the host process and do not measure physical GPU memory use.

### Q8 projection follow-up

At `9f6b8284` the Apple Q8 shader flips the sign bit of each byte and inserts the biased value into a float with exponent 23. The spacing is exactly one there. Subtracting 2²³ + 128 recovers the signed integer. The two lanes keep the same partial dot product, scaling and reduction order. The non-owner masks its scale once per block, outside the loop over prompt rows. The hardware test's synthetic weights cover every byte value at every position in a packed word. Projection results are still checked by relative L2.

The Q8_0 language file contains 254 Q8_0 and 145 F32 tensors. Q4_K_M contains 217 Q4_K, 37 Q6_K and 145 F32 tensors. It does not select this shader. The six sets of 28 checks above were rerun after the shader update. All six passed, with the same measured errors and speech codes. The three new hardware tests and the six existing hardware and model checks passed as well.

In a separate `release-fast` experiment, four shader variants rotated through the same CLI replay in eight balanced rounds. All 32 outputs contained 78,720 samples and had the same WAV digest. The previous shader took 5.059 s at the median. Masking alone took 4.890 s and changing both operations took 4.766 s, with a median paired reduction of 5.3%. A separate one-row pipeline took 4.735 s. The shipping implementation keeps a single Q8 shader.

### Mandarin frame boundary

The [Mandarin question](README.md#live-server-comparison) asks the price of a yellow umbrella. The release CLI matched all ten frames and 24 IDs on both language files and all three policies at `ea99af22`. It answered “这把黄色雨伞的价格是七元。” The same-policy WebSocket replays returned the same text and audio.

A separate `release-fast` diagnostic on Q4_K_M showed why the frame comparison matters. Both GPU policies delayed “七” from the seventh input unit to the eighth while preserving the answer and the ten listen/speak decisions. The first 16 rows with a common prefix had relative logit L2 of 0.02954. At the split, the reference scored token 99612 at 25.01071 and the chunk terminator at 24.93825. The corresponding GPU scores were 25.03105 and 25.03895. CPU matched all 24 IDs. This diagnostic used temporary tracing in a separate build.

### Last speech packet

The Q4_K_M CPU recording had a very short final syllable. The [transcription checks](entrypoints.md#checking-the-words-in-the-generated-wavs) sometimes missed “元”. In a diagnostic copy of `9f6b8284` we recorded the speech codes passed to `Stream::decode`. We then increased the last unit's budget from 25 to 50 without changing the microphone, language IDs, earlier speech chunks or seed. Q4_K_M CPU sampled EOS immediately after its 25th final code, with probability 0.947. Its PCM was identical with both budgets. The upstream Python duplex loop draws up to 26 codes and discards the last draw. We retained its 25-code output limit.

For an independent check we passed the captured codes to the original Step-Audio2 Flow and HiFT modules used by [speech.py](speech.py). Use the default speaker cache, the five Euler steps, the same Flow noise (seed 17, 156 × 80 values placed after the 302 cached frames) and excitation noise (seed 18). The first Mandarin unit supplied 15 codes, the next two 25 each. The reference processed windows of 15, 28, 28 and 3 codes, retaining three lookahead codes each time before the final flush. We used the original eight-frame overlap and left-padded the first non-final packet to one second.

All six 25-code diagnostic replays reproduced the release PCM. Each had 24,000, 24,000, 24,000 and 6,720 samples per packet. The table compares decoded Rust PCM16 against float reference output, including the final 280 ms separately.

| Question | Language | Policy | Whole PCM relative L2 | Last packet relative L2 | Codes emitted in last unit with budget 50 |
|---|---|---|---:|---:|---:|
| Mandarin | Q4_K_M | CPU | 0.000466 | 0.000627 | 25 |
| Mandarin | Q4_K_M | Vulkan | 0.000502 | 0.000275 | 26 |
| Mandarin | Q8_0 | CPU | 0.000365 | 0.000295 | 25 |
| Mandarin | Q8_0 | Vulkan | 0.000382 | 0.000344 | 25 |
| English | Q4_K_M | CPU | 0.000772 | 0.001528 | 25 |
| English | Q8_0 | Vulkan | 0.000748 | 0.000754 | 25 |

The same short ending was audible with the independent acoustic renderer. This isolates the issue from packet loss and waveform cropping in the Rust transport. A matching transcript or waveform alone cannot guarantee clear pronunciation.

### Live timing

The [release build](performance.json) at `ea99af22` was tested on a 40-core M3 Max with 64 GiB of unified memory. The CLI and server executables were byte-identical on a repeat build. Timing runs used eight threads and disabled compute tracing. Each entry below is a median of three runs in seconds. The input is the same ten-second microphone replay on both quantizations. CLI runs include process startup and draining the last speech packet. Each server handled one cold request, three unpaced and three paced replays, then two cancellation checks. The cold request and cancellations are excluded from the medians.

| Language | Policy | CLI | CLI greedy voice | Unpaced WS | Paced WS | Connection to first PCM | Decision to first PCM |
|---|---|---:|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 13.571 | 9.809 | 9.441 | 12.029 | 6.833 | 0.965 |
| Q4_K_M | Vulkan | 5.730 | 5.862 | 4.638 | 10.229 | 5.901 | 0.498 |
| Q4_K_M | Auto | — | — | 4.470 | 10.259 | 6.278 | 0.844 |
| Q8_0 | CPU | 10.804 | 7.626 | 12.042 | 14.821 | 7.916 | 1.529 |
| Q8_0 | Vulkan | 5.525 | 5.732 | 4.489 | 10.247 | 5.942 | 0.520 |
| Q8_0 | Auto | — | — | 6.617 | 10.234 | 6.429 | 1.014 |

Unpaced clients send all input as quickly as the socket accepts it. Paced clients send 20 ms of audio every 20 ms. Both columns end at `session.closed`. The two rightmost columns are paced. Decision latency starts at `response.created`. Connection latency also includes waiting for the speaker. The first packet can contain padding. These are application timestamps on loopback, without a physical microphone or speaker.

Every completed replay used the same ten control decisions and the same 24 (Q4_K_M) or 21 (Q8_0) reference IDs. With speech temperature 0.8, Q4_K_M generated 97,920 samples on CPU and 93,120 on Vulkan and Auto. With greedy speech the CLI produced 100,800 and 98,880 samples on CPU and Vulkan. Q8_0 produced 78,720 samples in both cases. The CLI and the CPU and Vulkan WebSocket sweeps started without another Rust inference or compiler process. Some later trials, including Auto, overlapped other applications. The [run records](performance.json) include background load samples.

#### Equal output duration

A second sweep reversed the order of the six servers and recorded every packet length. Each served one cold request, three unpaced requests and three paced requests. In all 42 replays, the first three packets were 24,000 samples each. Only the fourth packet varied in length. The table uses the three paced trials per server. Arrival times start at connection. The last two columns estimate additional buffering from the observed arrival times, using the [24 kHz playback calculation](README.md#duplex-replay).

| Language | Policy | Median first packet (s) | Median 72,000 samples (s) | Median buffer (s) | Worst buffer (s) |
|---|---|---:|---:|---:|---:|
| Q4_K_M | CPU | 6.847 | 10.963 | 2.085 | 2.327 |
| Q4_K_M | Vulkan | 5.866 | 7.945 | 0.055 | 1.942 |
| Q4_K_M | Auto | 9.712 | 11.693 | 0.062 | 0.323 |
| Q8_0 | CPU | 7.091 | 11.844 | 2.513 | 3.329 |
| Q8_0 | Vulkan | 5.902 | 7.866 | 0.119 | 0.136 |
| Q8_0 | Auto | 6.679 | 8.299 | 0.000 | 0.434 |

Other workloads were active during this sweep. Vulkan beat CPU at the same output duration on both files by median arrival time. Individual results varied. The slowest Q4_K_M Vulkan replay reached the third packet at 12.568 s, and the median Q4_K_M Auto run was slower than CPU. A short median buffer is insufficient to guarantee gapless playback.

#### Comparison with OpenBMB's Live server

The first tests at text temperature zero measured packet delivery even when the speech was unusable. We retained the original records in `live.question` and `q8_followup.question` for diagnosis. Use [the repeat with audible speech](#first-audio-from-the-live-servers) for speed comparisons.

The upstream [speech sampler](https://github.com/OpenBMB/llama.cpp-omni/blob/a64932ec615e1463158129feaf2f0752d0c07a2e/tools/omni/omni.cpp#L3189-L3244) uses greedy speech when the text temperature is zero. Four sweeps on CPU and Metal gave the correct price in the text but every one of the 48 upstream recordings of speech codes had the same failure. The first code was followed by 51 copies of 4299. In a separate capture of the packets from the last 12 of those sessions, the loudest 20 ms window in each output was between −48.7 and −45.4 dBFS. Listening to the waveforms revealed a click followed by near silence. Even a nonzero first-packet RMS allowed these through. The Rust recordings in this capture contained the answer.

We set text temperature to 0.01 on **both** servers and kept speech temperature at 0.8. This enabled the upstream speech sampling path. We checked the actual recordings before using the new packet times. The original Rust CLI, WebSocket and ID tests still use zero text temperature.

The earlier CLI implementation at `74ee37e6` took 67.125 s on Q4_K_M Vulkan and 18.825 s on Q8_0 Vulkan in a separate three-run sweep, compared with 10.537 and 7.372 s on CPU. The Q4_K_M Vulkan output was 88,320 samples on that revision. The input, reference IDs and setup match the default CLI replay. Background load varied between sweeps. Use the within-revision CPU and Vulkan measurements to judge speed.

### Final release timing

We ran [the same replay](README.md#compare-cpu-and-vulkan) at `9f6b8284`. During the first set of 60 processes, no other Rust inference, server or compiler process was visible at launch, in one-second checks or at request boundaries. Overall GPU utilization before launch ranged from 0% to 87%. The host was shared. [The measurements](performance.json) under `q8_followup` summarize this set and the separate runs with other Rust jobs. The `repeat` section contains individual measurements from an independent rebuild. We reran the benchmarks after a local build-cache cleanup removed the first run's detailed logs.

The 60 processes handled 48 CLI invocations and 36 WebSocket connections. Each entry is a median of three trials in seconds. CLI times include startup and final audio drain. The greedy CLI and WebSocket tests use eight threads. For each server the first connection is cold and the next two are warm. Unpaced times give the cost of processing ten seconds of input as quickly as possible.

| Language | Policy | CLI 8 threads | CLI 12 | CLI 16 | Greedy CLI | Cold unpaced | Warm unpaced | Warm paced |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 12.784 | 11.483 | 12.175 | 10.194 | 10.231 | 9.406 | 12.333 |
| Q4_K_M | Vulkan | 5.560 | 6.923 | 6.177 | 4.797 | 4.322 | 4.202 | 10.238 |
| Q8_0 | CPU | 8.999 | 8.929 | 10.335 | 7.663 | 7.175 | 7.361 | 10.735 |
| Q8_0 | Vulkan | 4.729 | 9.259 | 5.712 | 4.592 | 4.317 | 4.169 | 10.221 |

At eight threads, CPU time divided by Vulkan time was 2.30 and 1.90 for CLI, and 2.24 and 1.77 for warm unpaced WebSockets, in Q4_K_M and Q8_0 order. Output lengths were unchanged from `ea99af22`. Q4_K_M Vulkan generated 0.20 s less audio than CPU at speech temperature 0.8. Q8_0 generated exactly 78,720 samples on both devices. Q8_0 at twelve threads was the exception in the CLI sweep. Its three Vulkan times were 4.643, 9.259 and 10.055 s versus 7.781, 12.513 and 8.929 s on CPU.

#### Same amount of audio

The first three packets each contain 24,000 samples. The third arrival therefore measures the same amount of audio on both devices. These trials use 20 ms pacing. All values are in seconds. Buffer estimates assume immediate local playback as described in the [replay instructions](README.md#compare-cpu-and-vulkan).

| Language | Policy | First packet from connection | 72,000 samples from connection | Decision to first packet | Median buffer | Largest buffer |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 6.854 | 11.060 | 1.007 | 2.233 | 2.471 |
| Q4_K_M | Vulkan | 5.845 | 7.894 | 0.428 | 0.030 | 0.049 |
| Q8_0 | CPU | 6.521 | 10.102 | 0.651 | 1.691 | 1.704 |
| Q8_0 | Vulkan | 5.879 | 7.812 | 0.450 | 0.110 | 0.111 |

#### Shared workstation

A separate rotation through 8, 12 and 16 threads used three fresh CLI processes per cell. Other Rust inference or compiler processes were visible at the start of 18 of the 36 runs. Median times include loading the model and draining the audio.

| Threads | Q4_K_M CPU | Q4_K_M Vulkan | Q8_0 CPU | Q8_0 Vulkan |
|---:|---:|---:|---:|---:|
| 8 | 11.384 | 6.046 | 7.185 | 4.171 |
| 12 | 10.423 | 4.522 | 7.876 | 4.718 |
| 16 | 13.169 | 4.840 | 9.555 | 5.910 |

Contention can reverse the result. In one sweep, 28 of 42 completed WebSocket replays began with another process visible. The warm unpaced medians for Vulkan were 23.506 s and 27.386 s on Q4_K_M and Q8_0, versus 9.996 s and 8.668 s for CPU. The last paced Q8_0 Auto trial also overlapped a local diagnostic run. Reversing the order of the six servers in another sweep gave Vulkan medians of 3.625 s and 4.499 s. The paced Vulkan client received 72,000 samples in 7.772 s and 7.752 s. The second Q8_0 Auto paced test took 10.187 s to close with the first packet at 5.777 s.

#### First audio from the Live servers

In the [matched test](README.md#live-server-comparison), all four backends received the same 4.8187-second English question, padded to ten seconds, and the same 6.016-second reference voice. We used the same language GGUF, F16 language KV, a 4,096-token context, eight threads, text temperature 0.01 and speech temperature 0.8. Each server process handled one connection. We alternated the two runtimes and both weight files. The reference was [OpenBMB/llama.cpp-omni at a64932ec](https://github.com/OpenBMB/llama.cpp-omni/tree/a64932ec615e1463158129feaf2f0752d0c07a2e) with Metal or CPU and a CPU vocoder.

Connection timing includes the handshake and session initialization, excluding server startup. The upstream server does more work before accepting input. At that point the client started the microphone clock and sent one-second units at one-second intervals. The end of the question is 4.8186875 s after microphone start. The upstream protocol has no equivalent of the final Rust drain event. The prompts, sampling rules, wording of the replies and packet sizes differ.

Each cell is the median of three sessions in seconds. Eleven of the 24 sessions overlapped another Rust job. The playback estimate uses the first three consecutive 20 ms windows reaching 10% of peak window RMS. Playback can only start after the corresponding packet arrives. The calculation includes preceding silence and gaps between packets. It excludes hardware delay.

| Language | Runtime | Connection to first packet | Question end to first packet | Offset in waveform | Question end to estimated speech | Connection to estimated speech |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | llama.cpp-omni CPU | 15.143 | 5.388 | 0.280 | 5.668 | 15.423 |
| Q4_K_M | llama.cpp-omni Metal | 9.268 | 1.964 | 0.340 | 2.304 | 9.608 |
| Q4_K_M | Rust CPU | 13.795 | 8.974 | 0.760 | 9.734 | 14.555 |
| Q4_K_M | Rust Vulkan | 6.848 | 2.027 | 1.080 | 3.258 | 8.079 |
| Q8_0 | llama.cpp-omni CPU | 20.165 | 6.513 | 0.240 | 6.753 | 20.405 |
| Q8_0 | llama.cpp-omni Metal | 12.048 | 2.944 | 0.260 | 3.204 | 12.308 |
| Q8_0 | Rust CPU | 14.496 | 9.675 | 0.700 | 10.375 | 15.196 |
| Q8_0 | Rust Vulkan | 6.940 | 2.117 | 0.740 | 2.857 | 7.680 |

The first Rust packet was 24,000 samples. The first upstream packet was 20,160. Q4_K_M Vulkan reached the speech threshold in the second packet. Measured from question end, it took 0.95 s longer than Metal to reach that point. Q8_0 Vulkan reached it 0.35 s sooner than Metal. Changing the threshold to 5% or 20% shifted this estimate by at most 20 ms.

All 24 sessions returned the right price in text. We listened to all eight distinct recordings. Both Q4_K_M and Q8_0 transcribed “seven dollars” from every recording, with and without a half-second of trailing silence. Some final consonants sounded short. A repeat with the last speech budget raised from 25 to 50 codes added one code for Q4_K_M CPU and none on the other three Rust configurations. The 25-code diagnostic runs reproduced the corresponding WebSocket PCM.

#### Repeat after rebuilding

The build directory changed and the new executable hashes differ from the earlier build. The Rust sources and compiler options were unchanged. A second build in the new directory produced identical binaries. The six embedded compute shaders, six device traces and eight distinct question waveform digests were checked again. Both GPU policies still ran the language decoder, microphone, Conformer, DiT and HiFT residuals on Vulkan.

The [repeat records](performance.json) retain every run, including contention. The first 16 runs revisited the slower Q8_0 result at twelve threads. We alternated which backend started each pair. Vulkan finished first in all eight pairs with 78,720 samples on both devices. Median time was 9.978 s for CPU and 5.248 s for Vulkan. The median of the eight paired speed ratios was 1.98. Other Rust jobs ran during every pair.

In a separate 84-request replay, 54 of 60 processes had contention or started with GPU utilization at least 90%. The table gives medians of three trials in seconds at eight threads.

| Language | Policy | CLI | Warm unpaced | Warm paced | Paced first packet | Paced 72,000 samples |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 9.650 | 11.509 | 12.529 | 7.038 | 11.471 |
| Q4_K_M | Vulkan | 5.616 | 4.802 | 10.250 | 6.000 | 8.542 |
| Q8_0 | CPU | 7.270 | 6.963 | 10.595 | 6.333 | 9.930 |
| Q8_0 | Vulkan | 7.057 | 4.802 | 10.232 | 5.997 | 8.401 |

The matched 24-session comparison also ran under load. From the end of the question, estimated playback started after 6.23 s on upstream CPU, 2.31 s on Metal, 11.91 s on Rust CPU and 3.23 s on Rust Vulkan with Q4_K_M. With Q8_0 the corresponding times were 6.93, 3.70, 8.42 and 3.61 s. A separate zero-temperature control reproduced the four upstream failures, each with 51 repeated codes. Use the positive-temperature runs for speech latency.

### Shared code and regression checks

The decoder recognizes MiniCPM-o by its model metadata, image token and embedding shape. Startup validation, CLI scoring and HTTP generation all use the same selection rule. The session can read normalized and residual rows for its caller without running a second forward pass. File mappings keep their owners until pending work finishes. Dispatch checks the precision tier, layout, active expert count and supported subgroup operations before selecting a short kernel. The F16 and F64 capability labels in the startup log now match the queried device fields.

On the same host, compare `74ee37e6` and this change with `cargo test --locked --profile release-fast --lib` and again with `--features vulkan`. The default run had 2,525 passes, two failures and 212 ignored on both revisions. The Vulkan run had 2,732 passes and seven failures on both. The ignored count rose from 498 to 501. All three added hardware tests ran separately and passed, including F16 and F32 KV rewinds, imported partial pages, and Q4_K and Q8_0 batches of 1, 2, 3, 11, 13, 15, 16, 17, 28, 31, 32, 33, 63 and 64 rows. All 187 shader modules passed the repository check with the CI compiler (glslang 16.2). Local glslang 16.7 reports a module difference for the unchanged `f32_dot_scale` shader.

The failing test names match by build. Both builds fail the Qwen3 ASR `full_attention_reduces_values_like_ggml_f32_dot` and `ops::attention_value` bitwise comparisons. The Vulkan build additionally fails the two Z-Image NEON tests for attention and SiLU and the three Nemotron-H SSM comparisons for dt, norm and scan. Their thresholds and implementations are unchanged.

## Speech, voice cloning and duplex

The following initial measurements use `74ee37e6`, before resident speech decoding. The component contracts and tolerances also apply to the optimized path.

Measured on 2026-12-26 with the official Q4_K_M and Q8_0 language GGUFs, F32 language KV, and the same auxiliary files on CPU, Auto and Vulkan. The checks below separate the numerical agreement of each stage from the behavior of a complete, freely generated answer. The references import the original Torch layers, execute ONNX on CPU or run CPU llama.cpp at `7d7f0287530bc8981690f361d8c1627dbae1c99a`. None of those runtimes ships in the inference path.

### Components and targets

| Stage | Pinned contract | Numerical check |
|---|---|---|
| Spoken text | Qwen3 final normalized rows after each spoken token, 4096 values per row. The prompt ends in `<\|tts_bos\|>`. | Exact 28 IDs for the teacher-forced reading of “Hello, world!”, including the four spoken IDs `9707, 11, 1879, 0`. Relative L2 below 0.05 for features. |
| Semantic projection and speech decoder | TTS GGUF with 143 F16 and 50 F32 tensors. Two semantic projections, width 768, 20 Llama blocks, 12 heads, 4096 F32 KV slots and 6562 logits including EOS. | Original fourth safetensors shard through Transformers. Compare normalized semantic features, decoder hidden and 16 steps of logits against a common code prefix. Check greedy codes separately. |
| Acoustic model | F32 upsampling encoder (206 tensors), flow extras (5), 16-block DiT (394) and prompt cache (5). Cache v2 holds 302 frames, 5 Euler steps and 2 guidance branches. | Step-Audio2 from `minicpmo-utils==1.0.6`, using the checkpoint's 5 steps throughout. Same initial noise. Relative L2 below 0.05. |
| Vocoder | F32 symmetric HiFT (246 tensors), 480 samples per Mel frame, 8 frames of overlap. | Same excitation noise. Check 24 kHz mono PCM length, finite values and relative L2 below 0.10. |
| Reference voice | F32 CAM++ with a 192-element embedding, S3 at 25 Hz with eight ternary digits, resampling and Mel filters. 920 tensors, of which 36 S3 transformer matrices can use lower precision. | Official ONNX, speaker cosine above 0.99, more than 95% matching codes at the **same** weight precision and feature relative L2 below 0.05. Score voice identity and content separately. |
| Duplex | 16 kHz microphone, optional image per second, 10 audio rows per unit, 6965 forbidden IDs plus TTS pad. Explicit listen/speak mode. | Compare complete decision and token sequences with llama.cpp on independently projected audio. Check framing, cancellation, ordered delivery, tail flush and 24 kHz output. |

### Reading and speech codes

The TTS GGUF contains the semantic projector. The separate four-tensor projector file is unnecessary. The transposed, fused GGUF output head has relative L2 0.003016 against the normalized original weights. The reference uses the same fused head for the decoder comparison. “Isolated” supplies the **same four language rows** to both implementations. “Full” starts from text in each engine. Values below are relative L2 except for the last column. The two logit columns compare 16 teacher-forced steps.

| Language | Policy | Raw language | Semantic | Fused input | TTS hidden | Full logits | Isolated logits | Full greedy codes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Q4_K_M | cpu | 0.09219 | 0.0465 | 0.001552 | 0.04139 | 0.01337 | 0.0002975 | 16/16 |
| Q4_K_M | auto | 0.09219 | 0.0465 | 0.001552 | 0.04139 | 0.01337 | 0.0002975 | 16/16 |
| Q4_K_M | vulkan | 0.09219 | 0.0465 | 0.001552 | 0.04141 | 0.0134 | 0.00035 | 16/16 |
| Q8_0 | cpu | 0.04016 | 0.01748 | 0.0005834 | 0.01838 | 0.005488 | 0.0003146 | split at 1 |
| Q8_0 | auto | 0.04016 | 0.01748 | 0.0005834 | 0.01838 | 0.005488 | 0.0003146 | split at 1 |
| Q8_0 | vulkan | 0.04016 | 0.01748 | 0.0005834 | 0.01841 | 0.005494 | 0.0002492 | split at 1 |

Both isolated runs produced 16/16 greedy codes across all three policies. Splitting the four spoken tokens into two duplex chunks, retaining the Llama KV and omitting text EOS produced 3/3 and 25/25 codes for both language files. The test also checks the resulting KV position.

Two full-chain differences remain visible.

- Q4_K_M raw language relative L2 **exceeds 0.05**. Projected semantic features, conditioning rows, decoder hidden and logits meet the feature limit. The input embeddings and first attention norm match at the recorded precision. The first visible difference is the layer-zero attention output (0.0005901 on Q4_K_M, 0.0006047 on Q8_0). After its residual and FFN the differences are 0.005067 and 0.002453. Disabling llama.cpp flash attention brought the initial Q4 attention error down to about 2e-7. Changing that setting in llama.cpp alone moved the final spoken rows by 0.0863 and 0.0377. Small changes in the reductions propagate through the quantized language tower. Disabling repacking did not eliminate the drift.
- Q8_0 full greedy decoding splits on the first speech code. The reference scores for 770 and 1490 are 19.9415 and 19.9709, versus 19.9090 and 19.8666 in Rust CPU. The two leading codes exchange rank. Feeding the Rust rows to Transformers also selects 770. The current regression checks both leading candidates and the first split position. This is **not** an exact end-to-end code match.

#### End of speech and a one-word reply

The published non-streaming speech decoder suppresses EOS for 50 codes. This can force extra words on a short input. The reading and answer paths suppress it for the first `min(5 × spoken text tokens, 50)` codes, subject to the output cap. For the four tokens in “Hello, world!” the independent decoder produced 39,360 samples with Q4_K_M language rows and 34,560 with Q8_0 at the shorter minimum. Both yielded “Hello world” under transcription. With the original minimum it produced 66,240 and 59,520 samples, transcribed as “Hello world B” and “Hello, word, word”. Free readings use independent noise. The shared-noise waveform check is below.

During self-review a Q8_0 image answer contained only token 6033 (“Red”) but yielded 96,000 samples, including additional syllables. The speech stage still sampled at 0.8 on a greedy answer. The fix passes the request temperature to both decoders on the spoken-answer routes. With seed 17 and temperature zero, we re-ran four CPU cases (image and video on both language files). For each case the original Torch decoder and the Rust decoder shared the captured spoken row and selected the same 26 codes. The shorter EOS policy produced 24,960 samples. With a minimum of 50, the reference repeated the word. The [one-word check](README.md#check-a-short-spoken-answer) tests duration and the cap and provides both reference recordings.

In the final release build, **all 12** image and video answers (two language files, three policies and two inputs) returned “Red”, token 6033, 26 codes and 24,960 samples (1.04 s) apiece. HTTP JSON and SSE matched the CLI. Listening to the two CPU image answers confirmed a single spoken word.

### Acoustic and waveform boundaries

Each row uses the same reference codes, default voice and exported random inputs. The first wave contains 24000 samples. The four-part replay includes a cache eviction, three codes of lookahead, symmetric overlap and a final short chunk. The combined check feeds native flow output to native HiFT, producing 83520 samples. The isolated HiFT check uses the reference Mel frames.

| Policy | Encoder | First Mel | Trimmed encoder K | Trimmed DiT K | Last Mel | First PCM | Isolated stream | Combined stream |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | 5e-07 | 4.64e-07 | 3.226e-07 | 2.815e-07 | 5.604e-07 | 6.159e-06 | 0.0005935 | 0.001206 |
| Auto | 3.328e-07 | 3.921e-07 | 1.91e-07 | 2.268e-07 | 5.148e-07 | 5.25e-06 | 0.0005934 | 0.0005559 |
| Vulkan | 4.283e-07 | 3.989e-07 | 3.243e-07 | 2.447e-07 | 5.602e-07 | 5.25e-06 | 0.0005934 | 0.001191 |

Self-review found that the DiT prepends the current KV while the conformer appends it. Concatenating both in the same direction passed the first chunk and produced 0.25488 combined PCM error after eviction. Correcting the ordering and reproducing the low-rate cache packing removed that failure. The retained replay checks both cropped key caches, later Mel frames and the joined waveform. Pitch and excitation errors stayed below 0.00015.

### Cloning and loss from weight conversion

Only 36 S3 projections change precision. The other 884 tensors stay F32. For the matching-weight reference, the oracle replaces those MatMuls in the original ONNX graph with independent dequantizations of the packed weights. It also exports the eight pre-rounding values. “Against F32” measures the separate effect of conversion on a 3.692 s reference. The final column records the maximum device submission count in each traced reference/clone test process.

| S3 | Against F32 | Against matching ONNX, each policy | Worst first cloned Mel L2 | CPU / Auto / Vulkan submissions |
|---|---:|---:|---:|---:|
| F32 | 93/93 | 93/93 | 1.14e-06 | 0 / 1141 / 1268 |
| F16 | 93/93 | 93/93 | 1.14e-06 | 0 / 1141 / 1268 |
| BF16 | 93/93 | 93/93 | 1.14e-06 | 0 / 1141 / 1268 |
| Q8_0 | 92/93 | 93/93 | 1.31e-06 | 0 / 1141 / 1268 |
| Q4_K | 86/93 | 93/93 | 1.22e-06 | 0 / 1141 / 1268 |
| Q5_K | 91/93 | 93/93 | 1.27e-06 | 0 / 1141 / 1268 |
| Q6_K | 91/93 | 93/93 | 1.3e-06 | 0 / 1141 / 1268 |

All three policies matched all 93 codes at each corresponding precision. Q4_K changes seven codes compared with F32, more than the other conversions. This is a fidelity cost of that export. The default conversion keeps F32. Minimum speaker cosine was 1. The worst relative L2 values were 1.13e-05 for the embedding, 1.954e-06 for S3 Mel, 1.582e-06 for pre-rounding digits and 1.257e-06 for prompt Mel.

We also checked 8,000, 17,023 and 160,000 input samples (0.5 s, a partial hop and 10 s) at 16 kHz using F32. All three policies matched 13/13, 27/27 and 250/250 S3 codes respectively. Minimum speaker cosine was 1. The worst relative L2 values were 1.726e-05 for the embedding, 2.794e-06 for S3 Mel, 1.597e-06 for pre-rounding digits and 1.311e-06 for prompt Mel. Worst relative L2 for the first cloned Mel was 2.155e-06.

For the content check we synthesized “The little red train arrived at the station.” at seed 17 and temperature 0.8 with the default voice and two local, single-speaker references. The following cosine scores use the independent ONNX CAM++ model on resampled output. The generated rows should favor their own reference.

| Q4_K_M CPU, both CLI and WAV HTTP | Samantha | Daniel |
|---|---:|---:|
| Samantha-conditioned | 0.84154 | 0.59534 |
| Daniel-conditioned | 0.49266 | 0.89755 |

Q4_K_M speech recognition recovered the eight words of the reading for all three voices after ignoring transcription prefixes and punctuation. It recovered “你好，今天是星期二。” and “今天下午三点出发” in the Chinese probes. In audio chat both the normal and cloned replies retained Tuesday, the yellow umbrella and the seven-dollar price. The isolated color response had ID 6033 (“Red”). Its audio was transcribed as “read”, so the one-word audio example cannot establish spelling. Recognition through the same model is a smoke check. These two voices and short samples do not establish perceptual quality across speakers or languages.

### Streaming and duplex

The independent Whisper reference yields 10 × 4096 rows per second. Relative L2 on two seconds was 0.001883 on CPU and 4.14e-6 on both device policies. A 31 s CPU replay covering the 30 s window reset and ten-second waveform eviction produced 310 × 4096 values with relative L2 0.000655 and peak absolute error 0.01957. A separate 128-token CLI replay retained complete units across repeated context shifts and returned all 20 decisions.

For the ten-second control probe, `L` means listen and `S` means speak. The independent Q4_K_M sequence is `LLLLSSSSLL` with 24 tokens and Q8_0 is `LLLLSSSLLL` with 21 tokens. The WebSocket probe cuts each second into three unequal messages, while CLI receives whole seconds. The two workers allow microphone input while audio from the previous unit is rendering. Interruption uses explicit `response.cancel`. A successful response to cancellation suppresses subsequent output for that ID. A new turn can then use the same connection.

#### First different decisions

Adding the voice reference or an image can change timing and wording. To separate small differences in the logits from the effects of a different history we compared scores on the same prefix. The CPU diagnostic recorded all 151748 logits **before** masking or applying a repetition penalty. For later steps it consumed the reference token even when the Rust prediction differed. A second run replaced the microphone, reference voice and image rows with the independently exported F32 rows while keeping the language weights and forced tokens unchanged. None of these overrides is enabled during inference.

| Language | Extra input | Same-prefix hits | Logit L2 | Worst row L2 | With reference rows, hits | With reference rows, L2 |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | None | 24/24 | 0.03530 | 0.12565 | 24/24 | 0.02778 |
| Q8_0 | None | 21/21 | 0.01160 | 0.03546 | 21/21 | 0.01216 |
| Q4_K_M | Voice | 26/27 | 0.02505 | 0.17251 | 26/27 | 0.03721 |
| Q4_K_M | Image | 28/29 | 0.03539 | 0.09394 | 27/29 | 0.03151 |
| Q4_K_M | Both | 27/28 | 0.03006 | 0.21896 | 27/28 | 0.03488 |
| Q8_0 | Both | 26/27 | 0.01407 | 0.04654 | 27/27 | 0.01496 |

The aggregate L2 is the norm of the concatenated differences divided by the norm of the reference, with no centering. Several single rows exceed 0.05. Each comparison starts from an empty session. The following scores are from the diagnostic test build with Vulkan available and CPU selected. The separate [CLI trace](README.md#duplex-replay) follows free generation only through the first disagreement, so it can yield different totals. The CLI trace gave relative L2 of 0.02835 / 0.01103 on the complete microphone-only probes. Through the first different prediction the corresponding values were 0.01992 (Q4 voice, 4 rows), 0.02935 (Q4 image, 6 rows), 0.02793 (Q4 both, 11 rows) and 0.01284 (Q8 both, 11 rows). It identified the same competing tokens on the same steps as the forced diagnostic.

| Language and extra input | Second, draw (one-based) | Reference winner / Rust winner | Reference raw logits | Rust raw logits |
|---|---:|---|---|---|
| Q4_K_M voice | 4, 1 | 151705 / 151706 | 17.15632 / 16.28735 | 16.88511 / 16.22385 |
| Q4_K_M image | 5, 2 | 35439 / 11201 | 20.46366 / 20.40750 | 20.18529 / 20.34841 |
| Q4_K_M both | 5, 5 | 151718 / 576 | 28.98347 / 28.97289 | 28.45871 / 28.71055 |
| Q8_0 both | 5, 5 | 576 / 151718 | 29.26931 / 29.20327 | 29.18075 / 29.20487 |

On the voice case the repeated listen ID is divided by 1.05. Its lead of 0.052 in the reference becomes a deficit of 0.143 in the CPU diagnostic. The two combined cases exchange the chunk boundary with the first word of the next phrase. Substituting the independently computed features removes that split on Q8_0 only. These observations implicate both the language tower's numerical sensitivity and the media features. No decision thresholds were adjusted to match these samples.

The following table uses **free generation**. The independent reference gets the same microphone input plus a voice recording, a red image in the first unit, or both. Complete units require identical token lists. Actions compare only listen/speak. The CLI and WebSocket used the same seed and policy for each row. The final column counts Vulkan submissions in the CLI and dispatch log entries on the socket. The strict token check reports differences even if the transcripts agree.

| Language | Policy | Extra input | Reference | Rust | Actions | Complete units | Samples | CLI / WS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | Voice | LLLLSSSSSL | LLLSSSSSLL | 8/10 | 4/10 | 118080 | 0 / 0 |
| Q4_K_M | CPU | Image | LLLLSSSSSL | LLLLSSSSLL | 9/10 | 5/10 | 102720 | 0 / 0 |
| Q4_K_M | CPU | Both | LLLSSSSSSL | LLLSSSSSLL | 9/10 | 5/10 | 120000 | 0 / 0 |
| Q8_0 | CPU | Both | LLLSSSSSLL | LLLSSSSSSL | 9/10 | 5/10 | 109440 | 0 / 0 |
| Q4_K_M | Auto | Both | LLLSSSSSSL | LLLSSSSSLL | 9/10 | 5/10 | 126720 | 7443 / 7427 |
| Q8_0 | Auto | Both | LLLSSSSSLL | LLLSSSSSSL | 9/10 | 5/10 | 132480 | 7447 / 7431 |
| Q4_K_M | Vulkan | Both | LLLSSSSSSL | LLLSSSSSLL | 9/10 | 5/10 | 126720 | 11690 / 11674 |
| Q8_0 | Vulkan | Both | LLLSSSSSLL | LLLSSSSSSL | 9/10 | 5/10 | 132480 | 11836 / 11820 |

### Entry-point evidence at `74ee37e6`

The [entry-point matrix](entrypoints.md) gives the inputs, output lengths, timings and dispatch counts for 42 combinations of two language files, three compute policies and seven S3 precisions. Each full-precision S3 run covered both reference voices, short and regular readings, four spoken-answer inputs, microphone replay and cancellation. The six compressed exports were checked with the fixed cloned sentence. Those comparisons are independent of the later temperature fix for generated answers.

In the 163 comparisons against CLI WAV at `74ee37e6`, the worst relative L2 of the 24 kHz PCM was 0 (limit 0.10). The counts include one additional voice-cloned reply to an audio request. Scoring compares samples at their original positions. The JSON and SSE summaries had to agree on text, token IDs and both counts. Mutating any of these fields, removing the final event or substituting silence caused the comparison to fail. This checks transport consistency. The separate Torch and ONNX tests above check the model computation.

The plain microphone probe matched all 10 listen/speak decisions and all 24 (Q4_K_M) or 21 (Q8_0) tokens on every policy, for both the CLI and WebSocket. All six cancellation replays passed. CLI and WebSocket also agreed on the complete generated tokens of the eight additional media probes above. Their maximum PCM relative L2 was zero across the two transports. **None** of those eight free runs matched the complete independent token sequence.

#### Speaker and content checks at `74ee37e6`

The table contains 55 clips from that run. The separate [resident speaker table](entrypoints.md#speaker-checks) has 57.

The reference recordings have a mutual CAM++ cosine of 0.5332. For each generated clip, the margin is the cosine with its requested voice minus the cosine with the other voice. Every checked recording favored its requested voice. The separate Q4_K_M CPU answer with Daniel reached 0.9221 against Daniel. The Chinese sentence using the English Samantha reference reached 0.6142 against Samantha. These are diagnostic scores. The same speaker encoder family is used in synthesis and in the comparison.

| CLI or JSONL sample | Clips | Requested cosine | Minimum margin |
| --- | --- | --- | --- |
| Samantha sentence, all S3 exports | 42 | 0.8333–0.8747 | 0.2323 |
| Daniel sentence, F32 | 6 | 0.8575–0.8975 | 0.3779 |
| Samantha in duplex | 7 | 0.8395–0.8654 | 0.3754 |

The Q4_K_M CPU transcription probe recovered the fixed sentence in 54/54 readings (six default, six Daniel and 42 Samantha), ignoring its answer prefix, case and punctuation. All six greeting answers, six short “Hello world!” readings and six audio answers retained the expected words. Q4_K_M recovered the yellow umbrella and seven-dollar price from 5/6 microphone-only outputs and 8/8 extra replays. When retranscribing the Q4_K_M Vulkan microphone-only WAV it returned a marker instead of words, reproduced in a fresh process. Q8_0 retranscribed all 6/6 microphone-only recordings with the expected words, including that same WAV. The response text also contained the expected words. The test reused a transcription when the decoded PCM was identical.

#### F16 language KV

For the same seed and inputs, switching the language cache can change the conditioning rows and the duration of free speech. We repeated the control reference with F16 K and V in llama.cpp and obtained the same control tokens as with F32. All six Rust combinations matched that control. The table counts samples in the short reading, Samantha reading and microphone replay. It compares HTTP WAV, the cloned PCM stream and WebSocket to their respective CLI runs. The last column gives the submission counters of those three CLI processes and the server.

| Language | Policy | Hello | Clone | Duplex | Control tokens | Max L2 | Submissions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | 39360 | 67200 | 102720 | 24 | 0 | 0 / 0 / 0 / 0 |
| Q8_0 | CPU | 34560 | 60480 | 78720 | 21 | 0 | 0 / 0 / 0 / 0 |
| Q4_K_M | Auto | 39360 | 63360 | 98880 | 24 | 0 | 1172 / 2857 / 5496 / 12388 |
| Q8_0 | Auto | 34560 | 60480 | 78720 | 21 | 0 | 761 / 2857 / 4656 / 11137 |
| Q4_K_M | Vulkan | 39360 | 63360 | 99840 | 24 | 0 | 1339 / 3055 / 8821 / 16289 |
| Q8_0 | Vulkan | 34560 | 60480 | 78720 | 21 | 0 | 1339 / 3055 / 8387 / 15855 |

#### Understanding and scoring with speech components present

All 108 checks passed. Each configuration ran 18 checks, with four generation and four JEV calls on each of CLI and HTTP plus two SSE calls (text and image). The probes checked the five primes, red image, yellow umbrella in the recording and red video. All 48 choice responses selected A. For each row we required P(A) ≥ 0.95 and a maximum absolute CLI versus HTTP probability difference below 0.005.

| Language | Policy | Minimum P(A) | Max difference |
| --- | --- | --- | --- |
| Q4_K_M | CPU | 0.9999055 | 1.636e-07 |
| Q8_0 | CPU | 0.9991971 | 2.384e-07 |
| Q4_K_M | Auto | 0.9999248 | 1.636e-07 |
| Q8_0 | Auto | 0.9992098 | 2.384e-07 |
| Q4_K_M | Vulkan | 0.9999121 | 2.481e-07 |
| Q8_0 | Vulkan | 0.9991642 | 3.576e-07 |

#### Paced microphone and interruptions

The [paced CPU client](README.md#duplex-replay) sent a ten-second recording in 500 packets of 20 ms. Times in seconds are relative to opening the socket, rounded to 1 ms. The first answer begins after the fifth input unit. Each complete replay passed the same token and waveform checks as the unpaced one. A separate replay cancelled at the first audio packet while it kept uploading microphone data. The final column measures the interval from receipt of that packet to confirmation. Zero means that both events had the same rounded timestamp.

| Language | Load | First decision | Answer created | First audio | Created to audio | Closed | Cancel ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | Concurrent | 2.023 | 7.080 | 8.830 | 1.750 | 14.719 | 1 |
| Q8_0 | Concurrent | 7.927 | 9.906 | 11.311 | 1.405 | 16.094 | 1 |
| Q4_K_M | Sequential | 10.564 | 14.996 | 18.732 | 3.736 | 27.255 | 1 |
| Q8_0 | Sequential | 11.255 | 14.075 | 18.139 | 4.064 | 21.282 | 0 |

“Concurrent” includes other MiniCPM-o validation processes. “Sequential” runs one of these processes at a time. The host was shared throughout. An extra concurrent Q4_K_M run sent a further second and one partial packet, cleared the partial buffer and cancelled at 10.008 s. All eleven complete units produced a decision. The client measured 0.44 ms to the clear acknowledgement and 0.48 ms to cancellation.

For a longer CPU check we followed two copies of the ten-second fixture with the Daniel recording padded to 12 seconds and a final 20 ms packet. The client cancelled response 2 at its first audio packet. It required ordered frames, no further output for that ID, and completed audio for responses 1 and 3. All rows below produced 33 decisions for the 1,601 packets, including the padded tail. This crosses the 30-second Whisper window. With a 128-token context it also forces repeated removal of old units. This tests delivery and interruption, not transcript equivalence across context lengths.

| Language | Context | Load | Client pauses | Last send s | Closed s | Cancel ms |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 512 | Concurrent | 0 | 32.022 | 43.308 | 0.34 |
| Q4_K_M | 128 | Concurrent | 14 | 50.722 | 83.019 | 0.25 |
| Q8_0 | 512 | Concurrent | 21 | 71.188 | 90.182 | 0.26 |
| Q4_K_M | 512 | Sequential | 16 | 65.419 | 79.498 | 0.82 |
| Q8_0 | 512 | Sequential | 7 | 34.536 | 59.441 | 1.0 |

Two other concurrent cold starts (Q4_K_M with 128 positions and Q8_0 with 512) hit the microphone queue limit without flow control. The server explicitly rejected the next packet. The reruns paused transmission whenever twelve sent units still lacked a decision. Buffering avoids lost input but adds latency. A recording or slower client can wait for the next decision. A live application should bound its own backlog and account for playback delay. Cancellation timing excludes audio already buffered by the client.

#### Reusing the CPU server

We warmed each server with an unpaced microphone conversation. We then ran the paced ten-second replay twice on fresh connections and sent the longer 32.02-second input on a fourth connection. Each eight-thread repetition started a fresh server process. All 20 short runs agreed with the control tokens and met the waveform tolerance against the eight-thread CPU CLI with the same weights. All ten long runs completed turns 1 and 3, confirmed cancellation of turn 2 and returned all 33 decisions.

The median delay from response creation to the first audio event was 1.25 s across these 20 warm replays. The median cancellation acknowledgement time on the 10 longer replays was 0.36 ms.

The paired numbers are seconds in replay order. The first delay is measured from the response creation event. First audio and close are measured from opening the socket. The gap is the largest interval between successive audio events. The last three columns apply to the longer input only. System load varied between runs, so the differences cannot be attributed solely to thread count.

| Language | Threads | Delay | First audio | Close | Longest gap | Pauses | Long close s | Cancel ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | 8 (1) | 1.168 / 1.276 | 7.108 / 7.219 | 12.283 / 13.456 | 2.080 / 2.344 | 0 | 37.863 | 0.45 |
| Q8_0 | 8 (1) | 1.219 / 2.658 | 7.275 / 8.985 | 11.025 / 15.235 | 1.757 / 3.180 | 0 | 43.620 | 0.38 |
| Q4_K_M | 12 | 1.788 / 1.633 | 7.854 / 7.747 | 14.434 / 14.613 | 2.789 / 3.179 | 7 | 64.821 | 0.3 |
| Q8_0 | 12 | 0.745 / 0.897 | 6.538 / 6.766 | 12.036 / 11.657 | 3.281 / 2.795 | 0 | 43.525 | 0.36 |
| Q4_K_M | 8 (2) | 1.863 / 1.510 | 7.916 / 7.557 | 13.101 / 13.176 | 2.441 / 2.676 | 0 | 35.520 | 0.19 |
| Q8_0 | 8 (2) | 3.355 / 3.008 | 20.602 / 26.572 | 37.666 / 49.099 | 10.003 / 10.451 | 17 | 68.928 | 0.51 |
| Q4_K_M | 4 | 1.048 / 1.013 | 7.568 / 7.711 | 12.969 / 16.784 | 1.926 / 3.286 | 6 | 57.252 | 0.73 |
| Q8_0 | 4 | 0.766 / 0.628 | 7.069 / 6.767 | 12.272 / 10.997 | 2.574 / 2.187 | 0 | 38.862 | 0.26 |
| Q4_K_M | 8 (3) | 1.627 / 1.695 | 7.894 / 7.835 | 14.161 / 13.662 | 2.612 / 2.373 | 0 | 42.548 | 0.35 |
| Q8_0 | 8 (3) | 0.837 / 0.701 | 6.744 / 6.562 | 11.698 / 11.352 | 2.757 / 2.542 | 0 | 45.906 | 0.36 |

#### Additional protocol checks

On Q4_K_M CPU, additional WebSocket requests covered an image alongside the microphone, a reference voice, a partial final unit, two consecutive answers, cancellation followed by a fresh turn, cancellation after the first audio delta while draining and disconnect followed by reconnect. Invalid base64, unknown response IDs and bad session options returned error events. A busy socket rejected concurrent synthesis with 429. A valid 9 s 96 kHz WAV reached both HTTP and WebSocket even though its Base64 was 2304060 bytes. A reference over 2 MiB failed at both boundaries. A speech request over 3 MiB returned 413. Silence, a path disguised as audio, a missing frontend or mask, wrong component types and over-budget input were rejected. The streaming chat budget check returns 400 before event headers.

### Performance and device use

The Rust speech path keeps language KV on the host so it can read normalized hidden states. Auto and Vulkan offload eligible language and encoder projections, the semantic projector and the flow network's linears. Device submissions were measured on an Apple M3 Max. The TTS Llama embedding-input decoder, its F32 output head, CAM++, non-causal attention, normalization, audio preparation and HiFT run on the CPU. The pure host path uses the existing compute pools, vector operations and tiled kernels. No runtime dependencies or binaries were added.

Repeated transfers between the host and device limit this path. During review we grouped Q/K/V, projected both guidance branches of a causal convolution together and reused the modulation of the five fixed ODE steps. The cloned-prompt test alone went from 1,771 to 1,103 submissions on Auto and from 2,004 to 1,229 on Vulkan. The relative L2 of the first cloned Mel stayed below 0.000002 throughout that comparison. These counts exclude the separate reference-frontend test.

Stage timings use the same weights, lengths and thread count, with a batch of one. Each entry is the median of three runs on this shared host, in seconds. The CPU references use llama.cpp for language, the original TTS layers with the GGUF head for codes and Step-Audio2 for flow and HiFT. Language timing starts from an open model and includes creation of the decoding context. Code timing uses the same four exported language rows and six input embeddings. Rust includes conditioning and feeds the six embeddings sequentially. Transformers takes a precomputed block of six embeddings. The flow measurement starts from 50 encoded frames and 302 cached frames, including the first computation of modulation. HiFT uses supplied excitation. [Recorded runs](performance.json) include the individual times. Only one benchmark was active at a time. Other system load varied. These stage timings and the CLI times in the [entry-point matrix](entrypoints.md) measure different work.

| Stage | GGUF | CPU reference | Rust CPU | Rust Auto | Rust Vulkan |
|---|---|---:|---:|---:|---:|
| 28 language tokens | Q4_K_M | 1.412 | 1.412 | 21.298 | 31.535 |
| 28 language tokens | Q8_0 | 3.250 | 1.447 | 5.812 | 12.142 |
| 16 TTS codes | Q4_K_M | 0.411 | 0.114 | 0.116 | 0.108 |
| 16 TTS codes | Q8_0 | 0.366 | 0.103 | 0.100 | 0.104 |
| 5 flow steps | – | 0.502 | 1.309 | 2.748 | 2.750 |
| HiFT, 24,000 samples | – | 0.102 | 0.405 | 0.326 | 0.321 |

The duplex interface accepts input and cancellation during synthesis. It uses one-second model units. These measurements do not establish sustained one-second processing or a real-time latency guarantee.

### Self-review and regression checks

- The server has a dedicated voice backend wrapping the text backend. Scoring, text-only generation and multimodal understanding stay available. The speech handlers and duplex transport use the existing generation slot. A second request is rejected while it is occupied.
- Streaming workers keep the generation permit until both have stopped. Cancellation closes the interrupted turn in the language history, suppresses queued audio for that response ID and remains available while the last partial unit drains.
- The shared Qwen3 session now accepts additional known token rows without projecting logits. Speech uses this path only when hidden states are available. The shared Llama embedding-input path binds CPU workers to the CPU policy inside a device pipeline. The added regression test exercises that nesting. The shared Qwen3 prefill must also run with logits for generated answers. The existing host path can do both without duplicating the decoder.
- The existing Dots CAM++ entry point keeps 512 output dimensions, unpadded segment means and its variance floor. The reference frontend uses 192 dimensions, padded means and zero as the floor. Sophon already contains the required flow and signal operations. Exposing those helpers avoids a second copy. The dense F16/F32 projection path opts in to tiled weight reuse so that repeated speech projections do not have to pack the weights for every frame. The filtered release run covering shared operators, Qwen3, Llama, Dots, Sophon, EdgeInstant and voice routes passed 165 tests with 53 ignored.
- Release with Vulkan passed 90 CPU, 28 Auto and 28 Vulkan checks on Q4_K_M, including file-backed tests. The two Q8_0 conditioning and decoder checks passed on each policy. The 31-second CPU replay passed. Each of the 21 S3 and policy combinations passed both the frontend and prompt-cache tests. The test selections overlap. Some cover multiple models.
- Against the pre-speech commit `c1bb3402`, the existing Qwen3-0.6B CLI and HTTP both returned “Paris” for the capital of France. Both versions also chose Four over Nine on CLI and HTTP JEV. P(A) for CPU / Auto / Vulkan was unchanged at Q4_0 0.9985762 / 0.9985762 / 0.9985762, Q4_K_M 0.9998172 / 0.9998172 / 0.9997607. These checks used four threads, 512 positions and greedy text. No old Dots, Sophon, EdgeInstant or independent Llama weights were available for before/after synthesis or text checks. Coverage of those existing paths is limited to the shared tests.
- The updated offline visual and audio projections were rechecked with the same inputs after the tiled and parallel changes. CPU relative L2 was 0.005763 for the red tile and 0.0003926 for the audio. Auto and Vulkan were 0.005718 and 0.000005083 respectively.
- A separate release-fast build without Vulkan ran CLI and HTTP readings, cloned speech and transcription on the Auto fallback. Selecting Vulkan in that build exited with status 2 before writing audio.
- The default library suite on base `a1f9f3a2` passed 2,504 cases and ignored 202. With this patch it passed 2,524 and ignored 212. A clean replay on upstream `f23c76c0` gave 2,507 passes and 202 ignored before the patch and 2,527 passes and 212 ignored afterwards. **All four runs failed the same three pre-existing bitwise tests** in Qwen3 ASR attention, attention value reduction and mRoPE. Their thresholds are unchanged.
- Rust formatting, Ruff lint and format, C++ formatting, TODO audit, the 172-entry Default audit and whitespace checks passed. The build target inventory is unchanged.

## Scope and limitations

| Component or use | Implementation | Verification |
|---|---|---|
| Q4_K_M / Q8_0 GGUF, both projectors, TTS and token-to-wave bundle | Implemented | CLI, JSON, SSE, speech streams, JSONL and WebSocket on CPU, Auto and Vulkan. The raw Q4_K_M hidden error and Q8_0 speech-code split above remain open. |
| Reference voice in F32, F16, BF16, Q8_0, Q4_K, Q5_K and Q6_K | Implemented | [Matching-weight and transport checks](entrypoints.md). Full precision is the default. |
| Q4_0, Q4_1, Q4_K_S, Q5_0, Q5_1, Q5_K_S, Q5_K_M, Q6_K and F16 language releases | Shared GGUF loader, compatibility unconfirmed | No real-file tests on these releases. Only Q4_K_M and Q8_0 were available in this checkout. |
| Native full safetensors model | No runtime loader or complete conversion | The fourth shard is used only by the independent TTS reference. Full BF16 language quality loss is unmeasured. |
| Device-resident speech | Partial | The resident language path exposes hidden rows. Streaming Whisper, Conformer, DiT and HiFT residual blocks have device paths. The TTS decoder and parts of waveform synthesis still use the host. Only Apple M3 Max tested. |
| Video audio and interruption | Sampled frames or microphone units with optional image, explicit cancellation | Offline video uses up to eight frames and a separately supplied audio track. No automatic barge-in, echo cancellation or continuous camera capture was tested. |

Voice-identity scoring uses two local synthetic voices and a few short utterances. No broad language, human listening or latency study was run. JEV applies to the text answer under its media context. Direct waveform generation has no answer-choice probabilities.

## Initial offline verification

The following measurements are from the original offline support commit `c1bb3402`. The speech work above includes subsequent regression runs.

### Reproducibility

The reference implementation of the model is OpenBMB's MiniCPMO 4.5. For text we used the official GGUF template with thinking disabled, greedy sampling, and the same language GGUF in llama.cpp and Rust. The reference mtmd build was CPU only. The acoustic reference is an independent F32 execution of the official equations with weights from the same F16 audio component. There are no corresponding llama.cpp audio measurements for this projector.

| Component | Bytes | SHA-256 |
|---|---:|---|
| `MiniCPM-o-4_5-Q4_K_M.gguf` | 5026714400 | `1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932` |
| `audio/MiniCPM-o-4_5-audio-F16.gguf` | 660167904 | `d5b188ac7feaf98e17175c3f9bd14bf269301bfd187439fdaa3e3a494fc32ef7` |
| `vision/MiniCPM-o-4_5-vision-F16.gguf` | 1095113184 | `1453678cc4e4fe18de241952962e234f265cb8dda780773526103ab8ba82f421` |
| `MiniCPM-o-4_5-Q8_0.gguf` | 8707877536 | `ae6af22ad3b7f1a7bf667922af84b9eb3e2199cc86f402702eaf9b054054788d` |

The language config is 36 blocks, model width 4096, 32 Q heads / 8 KV heads of 128, 12288 SwiGLU width, RMS epsilon 1e-6, 1e6 RoPE base, and 151748 distinct vocabulary rows. The projector check includes a 448-pixel grid at patch size 14, 27 encoder layers, a 1152×4096 KV projection and 64 learned queries. Whisper uses 24 blocks at width 1024, 16 heads, a 1024→4096→4096 projector, and pool stride 5. Required markers and shapes are checked in the model module. Layout and tokenizer checks are exact. No operator is required to match F16 or quantized arithmetic bitwise.

### Numeric acceptance

The pinned test uses an exact discrete prompt and a greedy continuation. Floating-point feature checks require equal shapes, finite relative L2 error below 0.05, and report peak absolute error. Relative L2 is the Euclidean norm of the difference divided by that of the reference. These checks compare implementations applying the same quantized weights. They do not estimate the quantization error relative to the original BF16 checkpoint.

| Boundary | Reference | Shape or IDs | Result |
|---|---|---|---|
| Non-thinking user turn | llama.cpp CPU, same Q4_K_M and Q8_0 | 26 prompt IDs | 26/26, including the thought delimiters and whitespace |
| Prefill and cached greedy steps | llama.cpp CPU | 17,11,220,18,11,220,20,11,220,22,11,220,16,16 | 14/14, both files. Rendered text is `2, 3, 5, 7, 11` |
| Vision tower and 64-query resampler | pinned mtmd, red RGB tile | 64 × 4096 | relative L2 0.00584845, max absolute 0.061318 |
| Chunked Whisper and pooled language embeddings | CPU PyTorch reference on a 16 kHz speech sample | 37 × 4096 | relative L2 0.00064267, max absolute 0.004318 |
| Recognition | Local waveform of “Today is Tuesday. The yellow umbrella costs seven dollars.” | 9 words after stripping the task prefix and punctuation | CLI and HTTP transcribed the sentence. WER 0/9 on this smoke case |
| Image JEV | Red versus blue | CLI and HTTP | A in both. HTTP probability 1.0 on Q4_K_M |
| Audio and video JEV | Umbrella versus lamp, red versus blue | HTTP single choice | A and A on Q4_K_M and Q8_0 |

The audio sample is a locally spoken English fixture. Its model-generated transcription preamble is not part of the reference transcript. The visual case tests a single tile. Multi-image, slicing and frame sampling have layout checks. A red clip does not measure temporal reasoning. Full model BF16 comparison, multi-scene video and general WER datasets remain open.

### CLI and HTTP matrix

The two component files are always F16 with F32 norms and biases. CPU uses the shared SIMD/thread pool. Vulkan offloads the tower linears and Qwen3 decoding. Attention in the two media encoders, pooling, layer norms and input processing stay on the CPU. The text runtime uses standard Qwen3 positions and the selected KV format. CLI text was also run with F16 and F32 KV. The standard server tests used F32 KV. Backend labels below reflect the observed execution, including Auto fallback. `stream` denotes a completion ending with the SSE terminator. For Auto with Vulkan enabled the Qwen3 runtime reported CPU fallback. Media linear dispatch can still select device kernels.

| LLM | Requested → execution | Capability | CLI | HTTP |
|---|---|---|---|---|
| Q4_K_M | CPU → CPU | Text | primes | JSON, stream |
| Q4_K_M | CPU → CPU | Still image | Red, JEV A | chat Red, JEV A |
| Q4_K_M | CPU → CPU | Audio | transcript | transcript, JEV A |
| Q4_K_M | CPU → CPU | Video | Red | Red, JEV A |
| Q4_K_M | Auto → CPU, non-Vulkan build | Text | primes | JSON, stream |
| Q4_K_M | Auto → Qwen3 CPU fallback (CLI), CPU build (HTTP) | Still image | Red | stream Red |
| Q4_K_M | Auto → Qwen3 CPU fallback (CLI), CPU build (HTTP) | Audio | transcript | transcript |
| Q4_K_M | Auto → Qwen3 CPU fallback (CLI), CPU build (HTTP) | Video | Red | Red |
| Q4_K_M | Vulkan → mixed | Text | primes | JSON, stream, JEV A |
| Q4_K_M | Vulkan → mixed | Still image | Red | stream Red |
| Q4_K_M | Vulkan → mixed | Audio | transcript | transcript |
| Q4_K_M | Vulkan → mixed | Video | Red | Red |
| Q8_0 | CPU → CPU | Text | primes | JSON, stream, JEV A |
| Q8_0 | CPU → CPU | Still image | Red | stream Red |
| Q8_0 | CPU → CPU | Audio | transcript | transcript, JEV A |
| Q8_0 | CPU → CPU | Video | Red | Red, JEV A |
| Q8_0 | Auto → Qwen3 CPU fallback | Text | primes | JSON, stream, JEV A |
| Q8_0 | Auto → Qwen3 CPU fallback | Still image | Red, JEV A | stream Red |
| Q8_0 | Auto → Qwen3 CPU fallback | Audio | transcript | transcript |
| Q8_0 | Auto → Qwen3 CPU fallback | Video | Red | Red |
| Q8_0 | Vulkan → mixed | Text | primes | JSON, stream, JEV A |
| Q8_0 | Vulkan → mixed | Still image | Red | stream Red |
| Q8_0 | Vulkan → mixed | Audio | transcript | transcript |
| Q8_0 | Vulkan → mixed | Video | Red | Red |

On Q4_K_M, CLI rejected an image with a missing projector or audio projector in its place. HTTP returned 400 for a missing attachment and for a 450-token output request whose image expansion exceeded the 512-token limit. With a sufficient budget the question before the image produced Red.

The Q4_K_M device trace shows `scope=resident_decoder backend=Vulkan` and increasing GPU submissions. The fast Qwen3 F32 tier is used. CLI comparisons use greedy decoding and an explicit 512-token limit. Oracle tests run the production CPU projections in optimized builds. HTTP questions and source fixtures are listed in the reproduction guide. The first forced-device run on the media towers hit the CPU-specific F16 tail. Selecting the repository's weight-only F16 activation binding fixed the device request. The language tower is not copied to an alternate implementation.

### Performance

2026-12-26, Apple M3 Max, macOS 27.3. One process per run, including startup, loading and any device initialization. Same greedy prompt (26 input tokens, 14 output tokens), batch one. Both commands used eight threads. See [measurements](performance.json). These single runs include cache and startup effects. The Vulkan path pays for uploading weights and dispatch for a short response. Media attention remains on the host. Operator timings were not isolated.

| Language GGUF | Engine | Wall seconds |
|---|---|---:|
| Q4_K_M | llama.cpp CPU | 3.666 |
| Q4_K_M | Rust CPU | 1.648 |
| Q4_K_M | Rust Vulkan | 11.928 |
| Q8_0 | llama.cpp CPU | 5.1 |
| Q8_0 | Rust CPU | 1.989 |
| Q8_0 | Rust Vulkan | 4.507 |

### Regression review

The shared slicing code now takes the tile size, alignment and slice count from either caller. MiniCPM-V 4.7 still passes its previous values. Its existing layout and encoder tests are part of the filtered suite. Qwen3 sessions consume precomputed embeddings through the same input surface used by the other vision adapters. Ordinary Qwen3 is protected by architecture, language dimensions, reserved vocabulary, embedding shape and paired-component checks.

The unmodified base and this branch both fail the three pre-existing bit-level checks in Qwen3 ASR attention, the attention value reduction and mRoPE. The base had 2,504 passes and 202 ignored tests. The branch had 2,511 passes and 205 ignored tests. The focused release suite including the three file-backed checks passed 68/68 with the Vulkan feature enabled. Those kernels and thresholds are unchanged.
