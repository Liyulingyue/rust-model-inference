# ArkTTS Realistic Air

`Audio8-TTS-Realistic-Air` uses the dedicated `arktts` / `arktts_codec` pair. The model is
loaded only by the `--tts` capability and emits mono 44.1 kHz PCM16 WAV or raw PCM. The
main model contains the slow and fast DualAR transformers; the codec contains the encoder,
codebooks, causal convolutions and decoder.

CLI, HTTP and Omni-to-TTS usage is documented in [usage/arktts.md](../usage/arktts.md).
The verification suite, numerical gates and same-host timing observations live in
[usage/arktts.md](../usage/arktts.md#9-验证与实测记录).

The converter supports F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q5_K and Q6_K. Each pair carries
the same bundle ID. Two dimensional dense projections use the shared `LinearExecutor` with
32-row staging chunks. Vectors, convolution weights, norms, biases and codebooks retain their
lossless source precision. Q4/Q5/Q6_K keep 896-wide rows in BF16 and quantize compatible 4864-wide
FFN down projections; codec resampling ConvNeXt projections remain F32 because activation QDQ
there can amplify small bin changes into waveform drift.
Q4_0 and Q4_1 also retain the codec's `quantizer.post_module.*` decoder transformer in F32.
Their main model and 60 encoder projections remain quantized; this avoids calibrated
waveform-gate failures on x86 CPU and M3 GPU without changing the shared kernels or tolerances.

Vulkan now runs the numerical graph on the device. Native-format projections reuse the shared
prepared matmul kernels. RMS/LayerNorm, BF16-rounded interleaved RoPE, F32 KV, causal/windowed
attention, residual/FFN updates, embedding lookup, top-k/top-p/Gumbel selection, codec causal/grouped
and transposed convolution, Snake/GELU/tanh and residual codebook search all execute on Vulkan.
`arktts-device` and `arktts-operators` logs report the graph, operator counts and transfer bytes;
`ComputeStats` supplies actual device submission counters. Intermediate activations and KV stay
in the arena; parity tracing deliberately adds checkpoint readbacks and reports those separately.

The host retains tokenization, request validation, seeded RNG, generation control and WAV encoding.
Immutable embedding lookup tables are decoded once to F32 during graph setup, while projection
weights retain their native GGUF storage and activation contract. `cpu` uses the existing SIMD
implementation, `auto` attempts each complete device graph and retries that stage on CPU after a
device failure, and strict `vulkan` returns the failure. Device allocations use checked arithmetic;
requests exceeding the device's storage-buffer/workspace or memory limits fail explicitly in strict
mode. This replaces the projection-only implementation described in the historical measurements below.
