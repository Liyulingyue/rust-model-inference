# Ming-Image-0.2-Design parity

- Checkpoint `inclusionAI/Ming-Image-0.2-Design` at ModelScope revision `7f495a3d6be7fc97f33b620ecfc9b7d93b7c3f7e`. [Weights](https://modelscope.cn/models/inclusionAI/Ming-Image-0.2-Design)
- Oracle `inclusionAI/Ming-Image` at commit `d5615110e3ae7d27f270eafe5556d669b2069971`, Diffusers 0.36.0, Transformers 4.57.1, eager attention. [Source](https://github.com/inclusionAI/Ming-Image/tree/d5615110e3ae7d27f270eafe5556d669b2069971)
- The checkpoint contains 16 weight files. Transfer them directly to the
  inference host and verify each SHA-256 against the pinned ModelScope file
  listing. The [validation record](validation.md) lists the results and gates.

The Python scripts call the official code in a separate checkout. They split
model placement at the text/DiT boundary so the whole checkpoint fits on one
48 GiB device. Tensor traces and PNGs stay on the inference host.

```sh
prompt='小熊 holding a "WELCOME" sign.'
python tools/oracle/ming_image/reference.py text --oracle "$MING_ORACLE" \
  --model "$MING_MODEL_DIR" --prompt "$prompt" --resolution 1024 \
  --stable-router --out oracle-text
python tools/oracle/ming_image/reference.py diffusion --oracle "$MING_ORACLE" \
  --model "$MING_MODEL_DIR" --condition-dir oracle-text --steps 3 --dtype f32 \
  --out oracle-sample --trace-dit

cargo build --locked --profile release-fast --features parity-trace,vulkan \
  --bin rust-model-inference --bin rust-model-server
RMI_MING_TRACE_DIR=native-sample target/release-fast/rust-model-inference \
  --model "$MING_MODEL_DIR" --prompt "$prompt" --resolution 1024 --steps 3 \
  --noise oracle-sample/initial_noise.f32 --compute cpu --out native-sample/output.png

python tools/oracle/ming_image/compare.py --actual native-sample \
  --text oracle-text --diffusion oracle-sample --dit
```

The shared initial latent isolates diffusion and decoder math from the seeded
noise implementation. Use `--seed 42` without `--noise` to compare noise
generation as well. The command above fixes ties by expert index for the
cross-runtime comparison. With `--device cpu --stable-router`, the probe
also reproduces the observed GPU autocast dtypes in the Bailing router.
Logits, sigmoid, and adjusted scores use BF16. Group reductions and route
weights use F32. Repeat the official text stage without `--stable-router`
to measure the effect of stock routing on the chosen device.

Use `--all-text-layers` with `compare.py --text` to locate the first failing
Bailing layer. The latest traces also include each MoE layer's router input,
logits, selected experts, and routing weights. Output `h20` is the final
normalized state in both runtimes.

After locating a failing checkpoint, replay that layer with its official
input. The command below compares `h17` using the official `h16` and the
same token IDs, positions, and weights. Generate the text traces with
`--stable-router` before running the replay.

```sh
RMI_MING_MODEL="$MING_MODEL_DIR" RMI_MING_ORACLE_TEXT=oracle-text \
  RMI_MING_TEXT_LAYER=17 RMI_MING_TRACE_DIR=rust-layer-17 \
  cargo test --locked --profile release-fast --features parity-trace \
  --lib same_input_bailing_layer_matches_the_oracle -- --ignored --nocapture
```

Once Rust has written the text trace, the official replay can read the same
input directly from that trace and load the selected block's weights. It
writes the official hidden output, MoE routing traces and a `bailing.json`
report with cosine and relative RMSE under the same text gates.

```sh
python tools/oracle/ming_image/reference.py bailing --oracle "$MING_ORACLE" \
  --model "$MING_MODEL_DIR" --input-trace native-sample --layer 17 20 \
  --stable-router --out oracle-same-input
```

Use `--chain` to start from the saved embeddings and feed each official
block's output into the next block. The script compares the selected hidden
states against the Rust trace. For a quantized run, pass the exact GGUF used
by Rust. Only one Bailing block is loaded at a time. Its packed linear weights
are independently decoded to F32 and the projected activations return to BF16.
Use the original model's configuration and tokenizer with `--model`.

```sh
python tools/oracle/ming_image/reference.py bailing --oracle "$MING_ORACLE" \
  --model "$MING_MODEL_DIR" --gguf "$MING_GGUF" --input-trace q8-sample \
  --layer 1 5 12 20 --chain --device cpu --stable-router --out oracle-packed-text
```

To isolate DiT and decoder math from text conditioning as well, make a
reference with `--dtype f32 --steps 1 --trace-dit` and reuse its saved tensors
in the ignored contract test:

```sh
RMI_MING_MODEL="$MING_MODEL_DIR" RMI_MING_ORACLE_TEXT=oracle-text \
  RMI_MING_ORACLE_DIFFUSION=oracle-f32-one-step RMI_MING_COMPUTE=cpu \
  cargo test --locked --profile release-fast --features vulkan,parity-trace \
  --lib same_input_dit_and_vae_match_the_f32_oracle -- --ignored --nocapture
```

For editing, pass the same
`--reference` to the official text-stage script and `--image` to Rust.
See the [usage](../../../docs/develop/MING_IMAGE.md) for the HTTP routes.

## Compare a GGUF against the official pipeline

On the inference host, install `gguf==0.18.0` in the official reference
environment. Use a destination with enough room for the F32-dequantized
checkpoint, up to about 100 GiB for the Design model.

```sh
sha256sum "$MING_GGUF"
python -m tools.oracle.ming_image.same_weights \
  "$MING_MODEL_DIR" "$MING_GGUF" "$MING_REFERENCE_CHECKPOINT"
```

Use `--model "$MING_REFERENCE_CHECKPOINT"` in both official commands above
and `--model "$MING_GGUF"` in Rust. Keep the prompt, reference image, seed,
steps, routing, and diffusion dtype fixed. The tool copies the checkpoint's
configuration and streams the GGUF tensors into the original shard layout.
Upstream `gguf` decodes block-packed weights to F32. The commands above use
the official pipeline's BF16 text and F32 diffusion paths. The numerical
comparison includes any differences from Rust's activation quantization.
To measure the effect of weight quantization alone, compare the two official
runs with the reconstructed checkpoint and the original checkpoint.

The bucket tables are derived from the official implementation. Its notice
is included in [LICENSE.inclusionAI](LICENSE.inclusionAI).
