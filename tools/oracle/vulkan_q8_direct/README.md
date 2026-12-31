# Vulkan Q8_0 unstaged projection kernel

`q8_matmul_cooperative_direct.comp` is the Q8_0 decode projection that reads
the activation where it is used instead of copying it into shared memory first.
The arithmetic is unchanged (same activation bytes, same order), so the output
must stay bitwise identical.

It is **off by default**. Turn it on with:

```sh
RMI_VULKAN_Q8_COOPERATIVE_DIRECT=1
```

## Measure it

```sh
cargo build --profile release-fast --features vulkan --bin rust-model-inference
python3 tools/oracle/vulkan_q8_direct/bench_direct_kernel.py --rounds 5
```

The script runs every checkpoint on this machine with the kernel off and on,
alternating the two so the GPU clock ramp moves the same way for both, and
reports the median of `--rounds` pairs plus whether the generated text (or the
TTS waveform) stayed identical.

Every checkpoint in the list needs a Q8_0 GGUF, because the kernel under test
is the Q8_0 projection. Models that are not on this machine are simply left out
of the list; add an entry when the weights arrive.

## Isolated numbers

The micro-benchmark lives in the Vulkan test suite:

```sh
cargo test --profile release-fast --features vulkan --lib \
  q8_cooperative_activation_staging_variants -- --ignored --nocapture
```

It compares the staged and the unstaged kernel within one run, so the clock
ramp cancels out.

## Results

`docs/develop/TODO.md` TODO-149 carries the measured tables (RTX 3060 Ti and
the NVIDIA discrete GPU machine) and the reasoning behind keeping the switch
off by default.
