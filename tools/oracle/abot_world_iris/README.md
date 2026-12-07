# Iris numerical reference

The model checkpoint is pinned to ModelScope revision
`b6476ea74e556817bfa2a2b2496a9aa6dbe4814b`. See the converter's source digests
and verify each downloaded file before exporting. The released DiT is
`CausalWanModel` with a 48-channel latent, width 3072, 24 × 128-wide attention
heads, 30 layers, a `1 × 2 × 2` patch and a 21-latent-frame attention window.
The six action adapter tensors include `[3072, 8192, 2, 2]` and two
`[3072, 3072, 3, 3]` convolution weights. The adapter adds to video patches.
For the 5.27B-parameter diffusion model, the reference `flow → x0` update is
checked at all four shifted timesteps.

Use a scratch checkout of [upstream ABot-World](https://github.com/amap-cvlab/ABot-World/tree/bb5303ebf3b4a85c80ce471a66072f4a7ff41ba9).
The PyTorch reference calls its umT5, Wan VAE, causal model, flow scheduler and
video decoder. Native BF16 follows the published precision with the official
ROCm SDPA fallback. For the F32 comparison, keep that SDPA computation in F32
and use F32 image normalization. `--gguf` reads a converted DiT with the independent
`gguf` Python reader and replaces its weight values before running the same graph.
For an F16 GGUF, use `--gguf` to compare the stored weights with F32
activations. The optional `--match-f16-inputs` flag reproduces the earlier
rounded-input Iris runs, including the patch convolution stored as a matrix.

For a CPU-only PyTorch build, apply the patch to the pinned scratch checkout
and pass `--device cpu` to `run_reference.py`. The patch moves Triton imports
into the sparse-attention path and defers CUDA device selection in the CPU
oracle's dependencies. [Oracle patch](oracle-cpu.patch)

```sh
git -C "$ORACLE" apply "$PWD/tools/oracle/abot_world_iris/oracle-cpu.patch"
```

```sh
python tools/oracle/abot_world_iris/run_reference.py --oracle "$ORACLE" \
  --weights "$IRIS_RELEASE" --inputs "$PWD/target/iris-inputs" \
  --output "$PWD/target/iris-reference"
cargo build --locked --profile release-fast --features vulkan,parity-trace \
  --bin rust-model-inference --bin rust-model-server
RMI_PARITY_TRACE="$PWD/target/iris-rust.jsonl" \
  target/release-fast/rust-model-inference --model models/iris-bf16.gguf \
  --mmproj models/iris-tae.gguf --video-request target/iris-inputs/request.json \
  --noise target/iris-inputs/noise.f32 --compute cpu --threads 12 --out target/iris.mp4
python tools/oracle/abot_world_iris/compare.py target/iris-reference/trace.jsonl target/iris-rust.jsonl
```

The fixture is 64 × 32 over two blocks. It includes a first image, one populated
reference slot, four masked slots and an action and local-prompt change after
the first block. It uses identical F32 Gaussian inputs at all transitions.
Token IDs and tensor dimensions are compared exactly. Floating-point tensors,
packed weight paths and decoded pixels use the thresholds in `compare.py`.
The RGB comparison uses decoder output before MP4 encoding.

The released pipeline samples the input images itself, so the fixture can ask
for the cases that sampling decides: `--slots head,front,left` populates three
of the five character slots, `--reference-size 64` asks for a reference that
has to be resized, and `--first-size 48x48` asks for a first frame whose
aspect ratio differs from the canvas. The reference resizes the references with
a bicubic filter and fits the first frame onto the canvas, and the Rust side
has to sample the same way.

```sh
python tools/oracle/abot_world_iris/run_reference.py --oracle "$ORACLE" \
  --weights "$IRIS_RELEASE" --inputs "$PWD/target/iris3-inputs" \
  --output "$PWD/target/iris3-reference" --slots head,front,left
```

Two blocks never reach the 21-latent attention window, so `--blocks 9` extends
the same fixture to nine blocks (28 latents). The window evicts from block 6 on,
and the extra checkpoints cover the eviction path. The runtime records one
checkpoint per control-state change while the reference records one per block,
so `compare.py` derives the structural counts from the rollout length and
compares the checkpoints both sides share.

```sh
python tools/oracle/abot_world_iris/run_reference.py --oracle "$ORACLE" \
  --weights "$IRIS_RELEASE" --inputs "$PWD/target/iris9-inputs" \
  --output "$PWD/target/iris9-reference" --blocks 9
```

The converter's contract tests need no framework:
`python3 -m unittest tools.converter.abot_world_iris.test_contract` covers the
digest check, the atomic publish and the component naming. The format tests
next to it need PyTorch, because they write real GGUF tensors.

Repeat with `--decoder fantasy` and `--mmproj models/iris-fantasy.gguf` for
FantasyDecoder. Its official first chunk emits 9 frames. The second emits 12
and the final flush emits 4. `smoke_http.py` uses the same fixture to check real
MP4 and optionally SSE transport over loopback.

See [usage](../../../docs/usage/abot-world-iris.md) and the [validation record](validation.md).
