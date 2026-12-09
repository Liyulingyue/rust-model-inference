# Jina v5 Omni Small Retrieval audio 对照

固定 llama.cpp `b96806d96061049a5b574269b049bf6241d63d46`，在独立副本中应用本目录的 `mtmd-audio-projection.patch` 和现有的 `../qwen35/qwen35-scalar-softmax.patch`。参考仓库保持原样。构建时关闭 Accelerate，运行时关闭 Flash Attention；这是逐位对照所用的 CPU 路径。

```sh
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/jina_audio/mtmd-audio-projection.patch"
git -C "$LLAMA_DIR" apply "$RMI_REPO/tools/oracle/qwen35/qwen35-scalar-softmax.patch"
cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-rmi-jina-audio" -DGGML_ACCELERATE=OFF -DGGML_METAL=OFF -DCMAKE_CXX_FLAGS=-DRMI_QWEN35_SCALAR_SOFTMAX
cmake --build "$LLAMA_DIR/build-rmi-jina-audio" --target llama-mtmd-cli -j 8
```

The projection patch is anchored on `GGML_ASSERT(embd != nullptr);` inside the
chunk loop, and it **appends**: a 30 s chunk lands after the previous one
instead of truncating it, so a long audio writes every chunk into one file in
order. The test derives the chunk count from the sidecar length
(`chunks * 750 * 1024`), so a multi-chunk audio compares chunk by chunk.

> The recorded bit-level result below is the **macOS ARM64** one. On
> x86-64 (2026-12-09) the same recipe runs, but the two sides differ
> everywhere — the mel does not match. See
> [TODO-016](../../docs/develop/TODO.md#todo-016-jina-v5-omni-audio-encoder--oracle-配方原来是坏的逐位结论复现不出来)
> for the localization and the next bisect step.

`LLAMA_DIR` 是固定 commit 的独立 llama.cpp 副本，`RMI_REPO` 是此仓库路径。测试输入是 16 kHz、单声道、PCM16 的 0.2 秒 440 Hz WAV，可用标准库生成：

```sh
python3 - <<'PY'
import math, struct, wave
with wave.open('/tmp/rmi-jina-440hz.wav', 'wb') as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(b''.join(struct.pack('<h', round(0.2 * 32767 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(3200)))
PY
```

WAV SHA256：`9540eac6175bf067b2091b4ac02b861def9559044f5da2693e02aedbd2aa4641`。Q8_0 LLM SHA256：`8fd3a363dd158a67bd19708f86b4f678908ef320cb8302fcae102ba7ed7f7d9f`；F16 audio mmproj SHA256：`ff2833fcd945aa8c6e19034d94db469c2560d081142fb41d8cc1b56cc303ae56`。

```sh
RMI_JINA_AUDIO_EMBD=/tmp/rmi-jina-audio-oracle.f32 "$LLAMA_DIR/build-rmi-jina-audio/bin/llama-mtmd-cli" \
  -m "$JINA_MODEL" --mmproj "$JINA_AUDIO_MMPROJ" --audio /tmp/rmi-jina-440hz.wav \
  -p 'Represent this audio for retrieval.' -t 1 -ngl 0 -fa off -n 1

RMI_JINA_AUDIO_MMPROJ="$JINA_AUDIO_MMPROJ" \
RMI_JINA_AUDIO_WAV=/tmp/rmi-jina-440hz.wav \
RMI_JINA_AUDIO_ORACLE_PROJECTED=/tmp/rmi-jina-audio-oracle.f32 \
  cargo test --release --lib jina_audio_projection_matches_llama_cpp_bits -- --ignored

cargo run --release -- --model "$JINA_MODEL" --embedding \
  --mmproj "$JINA_AUDIO_MMPROJ" --audio /tmp/rmi-jina-440hz.wav \
  --prompt 'Represent this audio for retrieval.' --threads 1 --embedding-output summary
```

对照覆盖全部 `750 × 1024` 个投影 F32 原始位（单个 30 s Whisper chunk）。长音频按 30 s 切块，per-chunk 投影是 byte-equal 对照 llama.cpp 的 `feat-v5-omni` fork mtmd split；LLM cross-attend 跨块由 llama.cpp 后续处理，本仓库的 `encode_audio` 只负责 audio encoder 自身。整体 byte 对齐应延伸到跨块拼接的 LLM 段，本目录目前只标定 audio encoder 的逐块输出。上述逐位结果限定为 macOS ARM CPU、单线程、标量 softmax、关闭 Flash Attention 的 Oracle 配置。
