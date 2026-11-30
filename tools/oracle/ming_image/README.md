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
cross-runtime comparison. Repeat the official text stage without
`--stable-router` to measure the effect of stock routing.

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

The bucket tables are derived from the official implementation. Its notice
is included in [LICENSE.inclusionAI](LICENSE.inclusionAI).
