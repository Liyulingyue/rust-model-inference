# MiniCPM-o 4.5 validation

**Experimental** · Apple silicon, arm64 macOS, 8 compute threads, 512 token context for the smoke tests. [Pinned files](pins.json) · [Commands](README.md) · [CLI and HTTP examples](../../../docs/develop/MINICPMO.md).

## Reproducibility

The reference implementation of the model is OpenBMB's MiniCPMO 4.5. For text we used the official GGUF template with thinking disabled, greedy sampling, and the same language GGUF in llama.cpp and Rust. The reference mtmd build was CPU only. The acoustic reference is an independent F32 execution of the official equations with weights from the same F16 audio component. There are no corresponding llama.cpp audio measurements for this projector.

| Component | Bytes | SHA-256 |
|---|---:|---|
| `MiniCPM-o-4_5-Q4_K_M.gguf` | 5026714400 | `1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932` |
| `audio/MiniCPM-o-4_5-audio-F16.gguf` | 660167904 | `d5b188ac7feaf98e17175c3f9bd14bf269301bfd187439fdaa3e3a494fc32ef7` |
| `vision/MiniCPM-o-4_5-vision-F16.gguf` | 1095113184 | `1453678cc4e4fe18de241952962e234f265cb8dda780773526103ab8ba82f421` |
| `MiniCPM-o-4_5-Q8_0.gguf` | 8707877536 | `ae6af22ad3b7f1a7bf667922af84b9eb3e2199cc86f402702eaf9b054054788d` |

The language config is 36 blocks, model width 4096, 32 Q heads / 8 KV heads of 128, 12288 SwiGLU width, RMS epsilon 1e-6, 1e6 RoPE base, and 151748 distinct vocabulary rows. The projector check includes a 448-pixel grid at patch size 14, 27 encoder layers, a 1152×4096 KV projection and 64 learned queries. Whisper uses 24 blocks at width 1024, 16 heads, a 1024→4096→4096 projector, and pool stride 5. Required markers and shapes are checked in the model module. Layout and tokenizer checks are exact. No operator is required to match F16 or quantized arithmetic bitwise.

## Numeric acceptance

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

## CLI and HTTP matrix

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

## Performance

2026-12-26, Apple M3 Max, macOS 27.3. One process per run, including startup, loading and any device initialization. Same greedy prompt (26 input tokens, 14 output tokens), batch one. Both commands used eight threads. See [measurements](performance.json). These single runs include cache and startup effects. The Vulkan path pays for uploading weights and dispatch for a short response. Media attention remains on the host. Operator timings were not isolated.

| Language GGUF | Engine | Wall seconds |
|---|---|---:|
| Q4_K_M | llama.cpp CPU | 3.666 |
| Q4_K_M | Rust CPU | 1.648 |
| Q4_K_M | Rust Vulkan | 11.928 |
| Q8_0 | llama.cpp CPU | 5.1 |
| Q8_0 | Rust CPU | 1.989 |
| Q8_0 | Rust Vulkan | 4.507 |

## Regression review

The shared slicing code now takes the tile size, alignment and slice count from either caller. MiniCPM-V 4.7 still passes its previous values. Its existing layout and encoder tests are part of the filtered suite. Qwen3 sessions consume precomputed embeddings through the same input surface used by the other vision adapters. Ordinary Qwen3 is protected by architecture, language dimensions, reserved vocabulary, embedding shape and paired-component checks.

The unmodified base and this branch both fail the three pre-existing bit-level checks in Qwen3 ASR attention, the attention value reduction and mRoPE. The base had 2,504 passes and 202 ignored tests. The branch had 2,511 passes and 205 ignored tests. The focused release suite including the three file-backed checks passed 68/68 with the Vulkan feature enabled. Those kernels and thresholds are unchanged.

## Remaining layers

1. Offline understanding with text output (this change). Expand parity coverage to larger image grids, mixed clips, the remaining GGUF quantizations, native weights and longer inputs. The other GGUF releases Q4_0, Q4_1, Q4_K_S, Q5_0, Q5_1, Q5_K_S, Q5_K_M, Q6_K and F16 lack real-file runs. No native safetensors loader or converter is provided here.
2. Complete the model-specific speech head, speaker conditioning and token-to-wave decoder, then validate waveform and speaker metrics on both entry points.
3. Streaming media prefill, synchronized audio/video, interruption and duplex state require the preceding speech components. Current video reads sampled frames. Speech input in a video must be supplied separately. No real-time, voice-cloning or speech-output claim is made.
