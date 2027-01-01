# Fun-ASR-MLT-Nano-2512 bundled GGUF

- Upstream checkpoint: [FunAudioLLM/Fun-ASR-MLT-Nano-2512](https://huggingface.co/FunAudioLLM/Fun-ASR-MLT-Nano-2512/tree/cf67a93).
- GGUF: [handy-computer/Fun-ASR-MLT-Nano-2512-gguf](https://huggingface.co/handy-computer/Fun-ASR-MLT-Nano-2512-gguf/tree/08f28dadd984030331802b2f9fbd9ecac97bf834).
- Reference: the official upstream FunASR
  ([QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) `model.py` with
  `funasr`), and for the macOS run also
  [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/tree/c5f26f94503e1dfe1ba48856e08feff4e74915a9),
  with MLT ITN enabled by default.

The bundled GGUF has 1,260 tensors and stores the complete encoder, adaptor,
Qwen3-0.6B decoder and tokenizer. The adapter in `src/models/funasr/bundled.rs`
validates the released contract and exposes existing loader names. FSMN
weights are repacked from channel-major to tap-major; matrix payloads are
borrowed without copying. All LFR frames enter the decoder.

## Reproduce against the official upstream FunASR

The upstream reference needs `funasr`, `torchaudio` and the official
`model.py` in the working directory. Clone
[QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) next to the
checkpoint directory so `remote_code="./model.py"` resolves, then collect
the reference transcripts and token ids:

```sh
python3 tools/oracle/funasr_mlt/official_reference.py \
  --model-dir FunAudioLLM/Fun-ASR-MLT-Nano-2512 \
  --samples-dir models/Fun-ASR-MLT-Nano-2512 \
  --output tools/oracle/funasr_mlt/official-reference.json
```

`verify.py --official-reference` then replays that JSON instead of
building the third-party `transcribe.cpp`:

```sh
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
python3 tools/oracle/funasr_mlt/verify.py \
  --official-reference tools/oracle/funasr_mlt/official-reference.json \
  --output tools/oracle/funasr_mlt/official-verification-linux-nvidia-ada-lovelace.json
```

The upstream `WavFrontend` defaults to Kaldi `dither=1.0`, which adds
Gaussian noise to the waveform, so the upstream features are not
reproducible between runs. `official_reference.py` disables the dither to
compare the deterministic pipeline that the Rust frontend implements.

## Reproduce

Download the pinned GGUF and the checkpoint's `example/ko.mp3` and
`example/en.mp3` under `models/Fun-ASR-MLT-Nano-2512/`. Convert the audio to
16 kHz mono PCM16 WAV:

```sh
cd models/Fun-ASR-MLT-Nano-2512
ffmpeg -i ko.mp3 -ar 16000 -ac 1 -c:a pcm_s16le ko.wav
ffmpeg -i en.mp3 -ar 16000 -ac 1 -c:a pcm_s16le en.wav
cd ../..
cargo build --locked --profile release-fast --bin rust-model-inference
target/release-fast/rust-model-inference \
  --model models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf \
  --audio models/Fun-ASR-MLT-Nano-2512/ko.wav --language ko --threads 8
FUNASR_MLT_GGUF=models/Fun-ASR-MLT-Nano-2512/Fun-ASR-MLT-Nano-2512-Q8_0.gguf \
  cargo test --locked --profile release-fast --lib bundled_mlt_matches_official_prompt_ids -- --ignored
```

For the identical auto-language prompt, build the pinned reference using its
CMake instructions and run `transcribe-cli -m <gguf> --backend cpu --threads 8
--kv-type f16 --itn --timestamps none <wav>`. The reference CLI's explicit
language parameter inserts the ISO code literally; the Rust CLI maps supported
codes to Chinese language names following the official FunASR prompt examples.

For token comparisons, apply [oracle.patch](oracle.patch) to a temporary
checkout of the pinned reference before building. It maps the two sample
language codes to the official prompt names and prints prompt and generated
IDs to stderr. Build the Rust CLI with `--features parity-trace` and run the
same samples with `RMI_PARITY_TRACE=<new-jsonl-path>` and
`RMI_PARITY_FILTER=asr.prompt_ids,asr.generated_ids`. Compare those arrays to
`oracle_prompt_ids` and `oracle_generated_ids` from the reference stderr.

See [validation.md](validation.md) for measured results and coverage.

## Six-format CLI and HTTP matrix

Download the remaining five files from the same pinned GGUF repository.
The harness verifies each published SHA-256, uses both upstream WAV samples,
starts a loopback HTTP server for each compute policy, and records prompt and
generated token IDs, actual device dispatch counts and wall times.

```sh
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  python3 tools/oracle/funasr_mlt/verify.py \
  --output tools/oracle/funasr_mlt/verification.json
```

The F16 checkpoint uses the pinned reference's Metal backend on M3 Max:
the CPU backend produces non-finite logits. Other formats use CPU reference.
On this device, Auto uses Vulkan for the encoder and CPU for the decoder,
according to the existing Qwen3 precision policy. Strict Vulkan requires
device projections, attention and resident decoder dispatches.

To exercise mixed CPU/Vulkan encoder dispatch in Auto, raise the existing
device threshold and repeat all six formats:

```sh
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
RUST_GPU_MIN_OUTPUTS=50000 \
  python3 tools/oracle/funasr_mlt/verify.py --policies auto \
  --output tools/oracle/funasr_mlt/fallback-verification.json
```

Both runs check that CPU, host-driven Vulkan and resident Vulkan projections
sum to 294 encoder/adaptor projections and 72 attention operations for every
request. The normal GPU path must record the resident SAN-M graph. For two
resident HTTP requests on one server the verifier also checks that the
second request uploads no additional static weights.

Add `--grow-decoder-cache` to the normal matrix to send a larger token budget
on the second strict Vulkan HTTP request. This checks that the decoder arena
grows while its GPU weight bytes remain unchanged.

For a matched untraced performance comparison, save the previous CLI and
server binaries and run:

```sh
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  python3 tools/oracle/funasr_mlt/benchmark.py \
  --before-cli /path/to/previous/rust-model-inference \
  --before-server /path/to/previous/rust-model-server \
  --output tools/oracle/funasr_mlt/resident-benchmark.json
```

The benchmark records two alternating CLI runs and three HTTP requests after
one warmup per format, backend and version. Use `--formats` and `--policies`
to select a subset.

The default kernel selection on M3 Max uses tiled Q4_K for 32 or more
activation rows and the row kernel for Q5_K and short Q4_K projections.
`RMI_GPU_KQUANT_TILED=0|1` explicitly overrides the selection. To measure
device execution using CLI Vulkan timestamps (without HTTP), run

```sh
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  python3 tools/oracle/funasr_mlt/profile_gpu.py --variant auto \
  --output tools/oracle/funasr_mlt/gpu-profile-auto.json
```

The profiler records the device clock at the encoder and decoder operation
boundaries, plus the host setup and stage wall times. Use `--variant row`,
`--variant kquant-tiled` or `--variant q8-transposed` for an A/B run.
See the measured [device profile](validation.md#device-timestamp-profile).

The F16 tiled projections, compact Q8_0 tile and fused prepared-F16 attention
are selected on the M3 Max by the shared operator recorder. For a matched
comparison with these three selectors disabled, alternate runs with the
same executable:

```sh
VK_DRIVER_FILES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json \
  python3 tools/oracle/funasr_mlt/profile_gpu.py --variant auto \
  --output tools/oracle/funasr_mlt/gpu-profile-f16-q8-attention.json \
  --control-output tools/oracle/funasr_mlt/gpu-profile-kernel-control.json
```

`RMI_GPU_F16_TILED`, `RMI_GPU_FUSED_ATTENTION` and `RMI_GPU_Q8_COMPACT`
each accept `0` or `1` for individual measurements. The new operator
results, numerical conditions and six-weight alignment are recorded in
[the optimization report](validation.md#f16-tiling-prepared-attention-fusion-and-q8_0-compact-tiling).
