# VoxLock

Native Rust adaptation of [arbazsiddiqui/voxlock](https://huggingface.co/arbazsiddiqui/voxlock): causal BSRNN voice isolation with an ECAPA frame-level context encoder and TFMap enrollment attention.

**Status: Experimental / partial adaptation.** The published F32 safetensors checkpoint and all four official ONNX v2 precision pairs are implemented and numerically aligned on both CPU and Vulkan. The Vulkan path is hybrid: cross-attention, the six-layer separator (band and band-communication LSTMs, projections, norms, residual) and the masker run on device, while enrollment, STFT/TFMap, band input projection, mask application and ISTFT stay on the host. `--features vulkan` is required for the device path; `auto` selects Vulkan when available and otherwise falls back to CPU, while strict `--compute vulkan` reports a clear error. The CLI and HTTP route accept 16 kHz mono PCM16 WAV of at most 10 minutes; resampling/downmix and the automatic `LiveStream` lock are not implemented. The whole-call API rejects longer input (the public streaming API has no limit), because the CPU path runs slower than real time and a single long upload would hold the server's enhancement slot for hours.

## Contract

- Upstream repository: `arbazsiddiqui/voxlock`, oracle pin `ece71a250e31c13b9a02700d51f65c0b8a8eae1e`.
- Hugging Face model revision: `1df3074af3359070ec1c08d9627f3a28d711b9b9`.
- Upstream license: Apache-2.0.
- No tokenizer, chat template, mmproj, or additional component. The network consumes 16 kHz mono PCM.
- A voice sample is 3 seconds (48,000 samples). Without an explicit sample, the loader uses the loudest 3 seconds in the first 15 seconds; inputs shorter than 3 seconds are returned unchanged. An explicit sample shorter than 3 seconds is an error.
- STFT: 512-point periodic Hann window, hop 128, reflect padding 256; 257 frequency bins split into 32 bands with widths `3×15, 6×10, 16×5, 64, 8`; six causal BSRNN blocks; 298-frame context; output gain `-0.5`.

| File | Bytes | SHA256 |
|---|---:|---|
| `model.safetensors` | 109,155,616 | `c90815e7cdd1a859029d2a7e8e9b30616b23d3abb183cbd38e4f79daab98ac42` |
| `config.yaml` | 2,431 | `786230c34b7f40f4a23eb1dd791d917010e74443a7e8125eee7e9f14fae0224b` |
| `onnx/v2/enroll.onnx` | 21,023,799 | `81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29` |
| `onnx/v2/enroll_fp16.onnx` | 10,893,975 | `96515a725cf0466450a41c565887a07e8c0fb0c89f6bbfbc01214433029a2f6c` |
| `onnx/v2/chunk.onnx` | 77,788,950 | `11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a` |
| `onnx/v2/chunk_fp16.onnx` | 38,947,947 | `c4850d3bff7cacfed360ef4708a448ced1b6bf0eb43aff06e764099c9db02e3b` |
| `onnx/v2/chunk_int8.onnx` | 56,560,589 | `c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172` |
| `onnx/v2/chunk_int8_full.onnx` | 53,918,181 | `74370a17831ef80bb834d9824f6ba36b3168ebbf472d47c3b23432049c577ad4` |

The quantized ONNX LSTM weights are accepted in either storage layout: ORT's `(directions, input, 4H)` quantization layout or the ONNX LSTM layout `(directions, 4H, input)`. The loader picks the permutation from the tensor's own dims, so a checkpoint that already stores the data ONNX-shaped is read correctly instead of being transposed on the wrong axes. Quantization scales and the dequantized weights are checked for `inf`/`NaN` at load time, like the float path.

`model.safetensors` contains 795 tensors. The inference path validates every tensor it uses (754 F32 tensors); the 29 `num_batches_tracked` counters and 12 ECAPA head tensors are not part of the exported frame-level enrollment path. The ONNX loader validates all used shapes/dtypes, the `fbank.mel` table, and the STFT basis; F16 and QInt8 values are dequantized to F32, including the per-direction LSTM scales and zero points.

## Coverage

| Weights | CPU | Auto (Vulkan build) | Strict Vulkan | CLI / HTTP | Validation |
|---|---|---|---|---|---|
| `model.safetensors` F32 | Implemented | Hybrid Vulkan | Hybrid Vulkan | `--enhance --model <dir\|file> ...`, `POST /v1/audio/enhancements` | Passed, 3 s / 9 s |
| ONNX `enroll` + `chunk` (fp32) | Implemented | Hybrid Vulkan | Hybrid Vulkan | Same | Passed, 3 s / 9 s |
| ONNX `enroll_fp16` + `chunk_fp16` | Implemented | Hybrid Vulkan | Hybrid Vulkan | Same | Passed, 3 s / 9 s |
| ONNX `enroll` + `chunk_int8` | Implemented | Hybrid Vulkan | Hybrid Vulkan | Same | Passed, 3 s / 9 s |
| ONNX `enroll` + `chunk_int8_full` | Implemented | Hybrid Vulkan | Hybrid Vulkan | Same | Passed, 3 s / 9 s |

CPU is always available. In a build without `--features vulkan`, `auto` stays on CPU and strict `--compute vulkan` returns “requires a build with --features vulkan”. In a Vulkan build, `auto` reports `backend=Vulkan` when the device supports the kernels (at least 256 workgroup invocations and 20 KiB shared memory for the wide tiles); otherwise it falls back to CPU with the reason. GPU LSTM weights are stored as FP16 and accumulated in FP32; lossy paths are checked with the tolerances below, not bitwise.

Other upstream formats (BF16, GGUF, Q8_0/Q4_K) are not published by this model; the four official ONNX variants above are the quantized coverage. JEV, text generation, embedding, and tokenizer routes do not apply. The public Rust `Stream` API accepts arbitrary 16 kHz chunks with a pre-enrolled sample and is exercised by the whole-call path; the HTTP/CLI route is non-streaming. Automatic live voice detection (`LiveStream`) is not implemented.

## Run

Build the existing binaries (no new binary target):

```sh
cargo build --locked --profile release-fast \
  --bin rust-model-inference --bin rust-model-server
```

For the Vulkan path, add `--features vulkan`. The default build has no Vulkan dependency and stays CPU-only:

```sh
cargo build --locked --profile release-fast --features vulkan \
  --bin rust-model-inference --bin rust-model-server
```

For the safetensors checkpoint, pass the model directory or `model.safetensors`:

```sh
target/release-fast/rust-model-inference --enhance \
  --model /path/to/VoxLock \
  --audio input-16k-mono.wav --out isolated.wav \
  --threads 4 --compute auto
```

The official ONNX directory defaults to the FP32 pair. Pass a specific `chunk*.onnx` file to select another official precision; the companion enrollment file is resolved automatically:

```sh
--model /path/to/VoxLock/onnx/v2/chunk_fp16.onnx
--model /path/to/VoxLock/onnx/v2/chunk_int8.onnx
--model /path/to/VoxLock/onnx/v2/chunk_int8_full.onnx
```

Alternatively, put symlinks named `enroll.onnx` and `chunk.onnx` in a directory and pass that directory. A directory containing `model.safetensors` selects the safetensors path before `onnx/v2`.

The server exposes the same capability:

```sh
target/release-fast/rust-model-server --enhance \
  --model /path/to/VoxLock/onnx/v2/chunk_int8.onnx \
  --host 127.0.0.1 --port 8080 --threads 4 --compute auto

curl --fail -H 'Content-Type: audio/wav' \
  --data-binary @input-16k-mono.wav \
  http://127.0.0.1:8080/v1/audio/enhancements --output isolated.wav
```

Set `RMI_COMPUTE_TRACE=1` to print the chosen backend (`backend=Vulkan` in a Vulkan build, `backend=Cpu` otherwise). Strict `--compute vulkan` is supported with `--features vulkan` and fails clearly when the build or device cannot provide it. Invalid media/audio returns HTTP 400, a busy enhancement returns 429, and an unsupported route returns 404. A failure inside the model (for example a checkpoint that produces a non-finite sample) returns HTTP 500 instead of being reported as a bad request.

The CPU path uses a NEON packed GEMM on aarch64 and a scalar one on x86_64, so the CPU numbers below are aarch64 figures; on x86_64 expect roughly 6x slower CPU inference and use `--threads 8` or the Vulkan backend. The Vulkan path is host independent.

## Reproduce alignment

The oracle is the pinned official Python package plus its ONNX Runtime sessions. Dependencies are oracle-only; no external BLAS or acceleration library is used by the Rust runtime.

```sh
python tools/oracle/voxlock/fixture.py --out-dir /tmp/voxlock-fixtures

python tools/oracle/voxlock/reference.py \
  --oracle-repo /path/to/voxlock-ref \
  --model-dir /path/to/VoxLock/onnx/v2 \
  --input /tmp/voxlock-fixtures/mix.wav \
  --precision fp32 --threads 4 \
  --output /tmp/voxlock-fixtures/oracle-mix-fp32.wav

target/release-fast/rust-model-inference --enhance \
  --model /path/to/VoxLock/onnx/v2/chunk.onnx \
  --audio /tmp/voxlock-fixtures/mix.wav \
  --out /tmp/voxlock-fixtures/rust-mix-fp32.wav \
  --threads 4 --compute cpu

python tools/oracle/voxlock/reference.py \
  --oracle-repo /path/to/voxlock-ref \
  --model-dir /path/to/VoxLock/onnx/v2 \
  --input /tmp/voxlock-fixtures/mix.wav \
  --precision fp32 --threads 4 \
  --output /tmp/voxlock-fixtures/oracle-check.wav \
  --rust-output /tmp/voxlock-fixtures/rust-mix-fp32.wav
```

Repeat the Rust CLI run with `--compute vulkan` (in the `--features vulkan` build) to exercise the hybrid device path; compare both CPU and Vulkan outputs against the same-precision ORT oracle.

The real-weight tests are marked `#[ignore]` because they need the checkpoint and the saved oracle tensors. Point them at a local copy with `VOXLOCK_MODEL_DIR` (the model root; the ONNX pair is resolved from its `onnx/v2` subdirectory) and run them with `--include-ignored`:

```sh
VOXLOCK_MODEL_DIR=/path/to/VoxLock cargo test --locked --features vulkan \
  --lib models::voxlock -- --include-ignored
```

The saved oracle tensors the ignored tests read are `voxlock_fixture_enroll3.npy`, `vx_oracle_fixture_{n,k,v}.npy`, `vx_chunk_oracle_wav.npy` and `vx_chunk_oracle_frames.npy`; regenerate them with the pinned oracle when the signal path changes.

`fixture.py` generates deterministic `enroll.wav`, `mix.wav` (3 s), and `full.wav` (9 s, with the first two 3 s segments used as the enrollment speaker). `reference.py` reports max absolute error, RMSE, cosine, model-load/inference time, and pass/fail against the predeclared thresholds. `parity.rs` is a standalone Rust CLI metrics harness for the same comparison; it does not add a Cargo binary target.

The fixed thresholds for Rust versus the **same-precision** ORT output are:

| Precision | max_abs | RMSE | cosine |
|---|---:|---:|---:|
| F32 | 5e-4 | 1e-4 | 0.99999 |
| F16 | 1e-3 | 2e-4 | 0.99999 |
| int8 | 1e-2 | 2e-3 | 0.9999 |
| int8-full | 2e-2 | 3e-3 | 0.9995 |

F16 and QInt8 paths, and the GPU FP16-LSTM-weight path, are intentionally evaluated with numerical tolerances rather than bitwise equality. The measured CPU/Vulkan results, quantization loss relative to FP32, entry/error coverage, and host details are in [validation.md](validation.md); original PyTorch and Rust CPU/Vulkan timings are in [performance.json](performance.json).
