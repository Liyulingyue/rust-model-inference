# VoxLock

Native Rust CPU adaptation of [arbazsiddiqui/voxlock](https://huggingface.co/arbazsiddiqui/voxlock): causal BSRNN voice isolation with an ECAPA frame-level context encoder and TFMap enrollment attention.

**Status: Experimental / partial adaptation.** The published F32 safetensors checkpoint and all four official ONNX v2 precision pairs are implemented and numerically aligned on CPU. There are no VoxLock Vulkan kernels; `auto` executes the CPU path and strict `--compute vulkan` is rejected. The CLI and HTTP route accept 16 kHz mono PCM16 WAV; resampling/downmix and the automatic `LiveStream` lock are not implemented.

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

`model.safetensors` contains 795 tensors. The inference path validates every tensor it uses (754 F32 tensors); the 29 `num_batches_tracked` counters and 12 ECAPA head tensors are not part of the exported frame-level enrollment path. The ONNX loader validates all used shapes/dtypes, the `fbank.mel` table, and the STFT basis; F16 and QInt8 values are dequantized to F32, including the per-direction LSTM scales and zero points.

## Coverage

| Capability | Weights | Compute | Requested backend | CLI | HTTP | Implementation / validation |
|---|---|---|---|---|---|---|
| Whole-call isolation | `model.safetensors` F32 | F32 | `cpu` | `--enhance --model <dir|file> ...` | `POST /v1/audio/enhancements` | Implemented / passed |
| Whole-call isolation | `model.safetensors` F32 | F32 | `auto` | Same | Same | Implemented / passed; actual backend CPU |
| Whole-call isolation | `model.safetensors` F32 | F32 | `vulkan` | Same, `--compute vulkan` | Server startup | Unimplemented (shared Vulkan kernels absent) / rejection checked |
| Whole-call isolation | ONNX `enroll` + `chunk` (fp32) | F32 | `cpu` | Same | Same | Implemented / passed |
| Whole-call isolation | ONNX `enroll` + `chunk` (fp32) | F32 | `auto` | Same | Same | Implemented / passed; actual backend CPU |
| Whole-call isolation | ONNX `enroll` + `chunk` (fp32) | F32 | `vulkan` | Same | Same | Unimplemented (shared Vulkan kernels absent) / rejection checked |
| Whole-call isolation | ONNX `enroll_fp16` + `chunk_fp16` | F16 storage, F32 compute | `cpu` | Same | Same | Implemented / passed |
| Whole-call isolation | ONNX `enroll_fp16` + `chunk_fp16` | F16 storage, F32 compute | `auto` | Same | Same | Implemented / passed; actual backend CPU |
| Whole-call isolation | ONNX `enroll_fp16` + `chunk_fp16` | F16 storage, F32 compute | `vulkan` | Same | Same | Unimplemented (shared Vulkan kernels absent) / rejection checked |
| Whole-call isolation | ONNX `enroll` + `chunk_int8` | QInt8 LSTM, F32 compute | `cpu` | Same | Same | Implemented / passed |
| Whole-call isolation | ONNX `enroll` + `chunk_int8` | QInt8 LSTM, F32 compute | `auto` | Same | Same | Implemented / passed; actual backend CPU |
| Whole-call isolation | ONNX `enroll` + `chunk_int8` | QInt8 LSTM, F32 compute | `vulkan` | Same | Same | Unimplemented (shared Vulkan kernels absent) / rejection checked |
| Whole-call isolation | ONNX `enroll` + `chunk_int8_full` | QInt8 LSTM + MatMul, F32 compute | `cpu` | Same | Same | Implemented / passed |
| Whole-call isolation | ONNX `enroll` + `chunk_int8_full` | QInt8 LSTM + MatMul, F32 compute | `auto` | Same | Same | Implemented / passed; actual backend CPU |
| Whole-call isolation | ONNX `enroll` + `chunk_int8_full` | QInt8 LSTM + MatMul, F32 compute | `vulkan` | Same | Same | Unimplemented (shared Vulkan kernels absent) / rejection checked |

Other upstream formats (BF16, GGUF, Q8_0/Q4_K) are not published by this model; the four official ONNX variants above are the quantized coverage. JEV, text generation, embedding, and tokenizer routes do not apply. The public Rust `Stream` API accepts arbitrary 16 kHz chunks with a pre-enrolled sample and is exercised by the whole-call path; the HTTP/CLI route is non-streaming. Automatic live voice detection (`LiveStream`) is not implemented.

## Run

Build the existing binaries (no new binary target):

```sh
cargo build --locked --profile release-fast \
  --bin rust-model-inference --bin rust-model-server
```

For the safetensors checkpoint, pass the model directory or `model.safetensors`:

```sh
target/release-fast/rust-model-inference --enhance \
  --model /path/to/VoxLock \
  --audio input-16k-mono.wav --out isolated.wav \
  --threads 4 --compute cpu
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

`auto` traces `backend=Cpu`; strict Vulkan is rejected. Invalid media/audio returns HTTP 400, a busy enhancement returns 429, and an unsupported route returns 404.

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

`fixture.py` generates deterministic `enroll.wav`, `mix.wav` (3 s), and `full.wav` (9 s, with the first two 3 s segments used as the enrollment speaker). `reference.py` reports max absolute error, RMSE, cosine, model-load/inference time, and pass/fail against the predeclared thresholds. `parity.rs` is a standalone Rust CLI metrics harness for the same comparison; it does not add a Cargo binary target.

The fixed thresholds for Rust versus the **same-precision** ORT output are:

| Precision | max_abs | RMSE | cosine |
|---|---:|---:|---:|
| F32 | 5e-4 | 1e-4 | 0.99999 |
| F16 | 1e-3 | 2e-4 | 0.99999 |
| int8 | 1e-2 | 2e-3 | 0.9999 |
| int8-full | 2e-2 | 3e-3 | 0.9995 |

F16 and QInt8 paths are intentionally evaluated with numerical tolerances rather than bitwise equality. The measured results, quantization loss relative to FP32, entry/error coverage, and host details are in [validation.md](validation.md); timing data is in [performance.json](performance.json).
