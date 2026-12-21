# Qwen-Drive-1.0-4B GGUF export

This exporter is fixed to the released Qwen-Drive component inventory in
`source-tensors.json` and llama.cpp commit
`b96806d96061049a5b574269b049bf6241d63d46`. It streams head payloads and
writes every output through a same-directory temporary file.

## Source checkpoints

| Component | Bytes | Tensors | SHA256 |
| --- | ---: | ---: | --- |
| VLM | 9,078,630,512 | 723 | `b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc` |
| planner-sft | 2,079,739,550 | 358 | `dcf5989ed292799e77f539b21e5d8b701566676c1c5d13038135e97f96e2d7b4` |
| planner-rl | 2,079,739,550 | 358 | `74478eb7ec5dea0d8144372ed7b60e6f508da7d9eb1522e567b391cad6dbaf29` |
| perception | 500,368,384 | 827 | `e964ca945f028bbbfadfdf9c1e47d31cfc3fe502d205eca0bb5a3d2c5ab450ae` |

Regenerate and review the manifest:

```bash
python3 tools/converter/qwen_drive/convert_qwen_drive.py inspect \
  /Users/gouzi/Documents/git/rust-model-inference/models/Qwen-Drive-1.0-4B \
  --write-manifest tools/converter/qwen_drive/source-tensors.json
```

## Export and verify

At least 16 GiB must be free. The observed preflight on 2026-09-11 had 25 GiB
available.

```bash
python3 tools/converter/qwen_drive/convert_qwen_drive.py export \
  /Users/gouzi/Documents/git/rust-model-inference/models/Qwen-Drive-1.0-4B \
  --llama-cpp /Users/gouzi/Documents/git/llama.cpp \
  --out-dir /Users/gouzi/Documents/git/rust-model-inference/models/Qwen-Drive-1.0-4B

python3 tools/converter/qwen_drive/convert_qwen_drive.py verify \
  /Users/gouzi/Documents/git/rust-model-inference/models/Qwen-Drive-1.0-4B \
  --out-dir /Users/gouzi/Documents/git/rust-model-inference/models/Qwen-Drive-1.0-4B
```

`verify` checks the source manifest, GGUF architecture/name/type/shape
directories, and every planner/perception payload digest. The llama.cpp
conversion preserves BF16 values while promoting required norms, biases, and
vision patch tensors to exact F32 representations.

| Output | Bytes | Tensors | SHA256 |
| --- | ---: | ---: | --- |
| `Qwen-Drive-1.0-4B-BF16.gguf` | 8,424,390,752 | 426 | `1d5aabe7f02ef97fdf173bad8bcaaf783af4d85bd07ea56cc3dd42d1f28deac9` |
| `Qwen-Drive-1.0-4B-mmproj-BF16.gguf` | 675,569,216 | 298 | `d0ba72870cca4073c0e3aaef251e36c6ff1061c6b76fa725cb55d518a11a3d9f` |
| `Qwen-Drive-1.0-planner-sft-BF16.gguf` | 2,079,728,448 | 358 | `7ab6abef07523192aad877bc0186dcc6c82c854f951f00ba00c7ce06bcf89cd9` |
| `Qwen-Drive-1.0-planner-rl-BF16.gguf` | 2,079,728,448 | 358 | `05f205728c822382650b6ee43f8c343da09f2dce381e399c86f891b4411b9b5a` |
| `Qwen-Drive-1.0-perception-F32.gguf` | 500,350,848 | 827 | `c1ac01ca2f3c70a67d2517969d43016373c4b30dca47ce82b29609739b9879c5` |

The official Qwen-Drive source Oracle is fixed at
`28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0`.

## Native runtime

Planning accepts the released SFT or RL planner and both `direct_planning` and
`reasoning_planning` modes:

```bash
target/release/rust-model-inference \
  --model models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-4B-BF16.gguf \
  --mmproj models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-4B-mmproj-BF16.gguf \
  --planner models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-planner-sft-BF16.gguf \
  --scenes data/demo/planning_scenes.jsonl \
  --image-root data/demo \
  --mode direct_planning \
  --num-samples 1 \
  --num-steps 10 \
  --seed 42 \
  --output predictions.jsonl \
  --threads 12
```

Perception requires a directory containing the six camera JPEGs and the
Oracle-generated `frame-manifest.json`:

```bash
python3 tools/oracle/qwen_drive/qwen_drive_oracle.py perception-frame \
  --source /path/to/Qwen-Drive \
  --expected-commit 28091c1532e869bc7aee91fc0aef6b3e6fd0b2e0 \
  --frames /path/to/Qwen-Drive/data/demo/perception/FRAME_ID \
  --model-root models/Qwen-Drive-1.0-4B \
  --output /path/to/Qwen-Drive/data/demo/perception/FRAME_ID/frame-manifest.json

target/release/rust-model-inference \
  --model models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-4B-BF16.gguf \
  --mmproj models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-4B-mmproj-BF16.gguf \
  --perception models/Qwen-Drive-1.0-4B/Qwen-Drive-1.0-perception-F32.gguf \
  --frames /path/to/Qwen-Drive/data/demo/perception/FRAME_ID \
  --output perception.json \
  --threads 12
```

The runtime writes planning JSONL or perception JSON through a same-directory
temporary file and publishes it with an atomic rename.

## Device path

The planning path takes `--compute vulkan`. Three graphs reach the device:

| Graph | Device coverage |
| --- | --- |
| VLM decoder (`qwen35`) | resident device graph, one submission per chunk (`scope=resident_hybrid_decoder backend=Vulkan`) |
| Planner head (`qwen_drive_planner`), linear layers | the 32 layers' projections (`scope=linear backend=Vulkan rows=50`), BF16 weights uploaded once |
| Planner head, attention | the attention over the joint scene/self key set runs on the device |

Everything else stays on the host: the CLIP vision tower (mmproj), the
planner's waypoint mRoPE / RMSNorm / adaLN fusion, and the whole perception
head. The perception head has no device kernels for
`grid_sample_bilinear`, `voxel_pool_depth` or `ms_deform_attn`, so the
perception path still has no complete device path.

Measured on an NVIDIA machine (aarch64, 20 cores, 121 GiB unified memory,
driver 580.173.02) with the official WOD-E2E demo scene (three views, four
frames each, 50-point trajectory, `--num-steps 10`):

| Configuration | Wall clock | User CPU | Peak RSS |
| --- | ---: | ---: | ---: |
| `--compute cpu` | 16m56.2s | 10594 s | 11.4 GiB |
| VLM on the device, planner on the host | 10m15.9s | 1388 s | 18.5 GiB |
| `--compute vulkan`, planner projections on the device | 9m43.6s | 918 s | 19.1 GiB |
| `--compute vulkan`, planner attention on the device too | 7m34.4s | 791 s | 19.1 GiB |
| the same, with the shared BF16 projection path parallelised | **3m15.0s** | 778 s | 18.7 GiB |

End to end the device path is 5.22x faster. The phase split is
`vision=85.3s prefill=761.2s planner=166.7s` on the host and
`vision=83.4s prefill=100.8s planner=9.4s` on the device: the planner's
phase drops from 166.7s to 7.6s once its attention leaves the host, because
the scalar kernel walks the whole scene KV for every query and every head,
and the prefill drops from 360.4s to 100.8s once the shared BF16 projection
path stops running one output element per thread (see below).

The device path is numerically close to the CPU path but not bit-identical:
the trajectories differ by at most 0.0403 m over a 6.4 m range (0.63%). The
resident VLM graph accounts for nearly all of that and the planner's device
kernels for the rest, because the BF16 dot product accumulates in a
different order. The CPU path stays the bit-exact reference.

What the planner still needs is a resident device graph: every projection
and every attention pays its own fence (about 2.5 ms each), and the joint
scene/self key set is uploaded again for every layer and step. The mRoPE,
the RMSNorm and the adaLN fusion also stay on the host, and they need their
own device kernels (the three-axis waypoint mRoPE is not the four-axis
interleaved one the text tower uses).

The VLM prefill is the largest remaining phase (100.8s of the 194s), and it
is held back by the shared Qwen3.5 device path rather than by anything
Qwen-Drive does. Its projections are BF16 under the llama.cpp contract (the
activation is rounded to BF16 and the sum is the correctly rounded one, which
the host gets by accumulating in F64), and the device used to run that
contract one output element per thread: the weights were re-read for every
token row, so a chunk's projections moved the whole weight matrix once per
token row. The device now keeps the contract (a compensated pair carries the
sum, so the result is still the correctly rounded one) and splits the
columns over four lanes, which shares each weight read over four token rows
and makes the reads coalesced. The projections are 3.6x to 4.9x faster and
the device output is byte for byte the one the serial path produced.

What is left in the prefill is the traffic: every projection still reads the
activation once per output row, so a tiled matmul (the activation in shared
memory, several output rows per workgroup) is the next step. The recurrent
layers are not the problem: their scan takes 7.5ms per 64-row chunk, and
this VLM has 24 of them out of 32 layers.

## Validation

```bash
python3 -m unittest tools.converter.qwen_drive.test_convert_qwen_drive -v
cargo test qwen_drive --lib --features parity-trace
python3 tools/converter/qwen_drive/convert_qwen_drive.py verify \
  models/Qwen-Drive-1.0-4B \
  --out-dir models/Qwen-Drive-1.0-4B
```

The pinned Torch 2.8 Oracle fixtures compare token IDs and raw F32 `u32` /
BF16 words; the checks do not use numerical tolerances.

The release CPU CLI produced parseable, finite JSON for official nuScenes frame
`90162f90eceb4ada9e595bc1adb71b5f`: 300 nine-value detections,
`[200,200,16]` occupancy, and `[200,400]` map. It took 22,886 seconds and
15,444,525,056 bytes maximum RSS on ARM64 macOS with 12 threads. Perception
remains **Experimental**: full CUDA end-to-end parity is unverified until the
NVIDIA gate runs.
