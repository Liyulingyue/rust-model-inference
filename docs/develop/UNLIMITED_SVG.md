# Unlimited-SVG performance

## Device-resident Vulkan pipeline

The vision graph uploads the normalized image once. SAM's global attention computes relative-position scores and applies tiled online softmax on the device. SAM, CLIP and the visual projector share resident activations. A device copy puts the 1,057 projected tokens into the decoder prompt. The decoder keeps rotary queries and keys, F32 KV, causal attention, expert routing and expert outputs on the device. Greedy generation reads one 4-byte token ID at a time and uploads the next token's 5 KiB embedding. Parity tracing additionally downloads selected checkpoints.

On December 4, 2026 (Asia/Shanghai), an original-BF16 strict-Vulkan CLI run on Apple M3 Max and MoltenVK 1.4.2 finished in 178.60 s with parity tracing. It used the same `shapes` image, eight threads, `release-fast` and a 384-token budget as the previous traced strict-Vulkan run below. Device submissions dropped from 3,529 to 681. The measured stages took 39.25 s for Vulkan setup, 15.72 s for vision and 84.08 s for the decoder. The previous run took 1,061.85 s. Other workloads shared this Mac during both runs, so the wall-time delta includes host-load variation. [Numerical validation](../../tools/oracle/unlimited_svg/validation.md)

With parity tracing disabled, serial runs of the same binary took 38.96 s with strict Vulkan and 552.12 s on CPU. Both generated the reference SVG bytes. Device setup took 23.72 s, vision 5.45 s and the decoder 9.02 s. Vision wrote 50,331,648 bytes for the input image and recorded zero host readback. The decoder wrote 721,920 bytes of text embeddings and read 556 bytes for its 139 decisions, including EOS. The BF16 request peaked at 6.66 GiB of tracked device buffers. Setup uploads the resident weights for each request. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json)

## Previous fused SAM feed-forward offload

When both projections selected Vulkan, each batch recorded the up projection, bias and GELU, and down projection in a single submission. The expanded activation stayed in the device arena. Rust read the final projection for the down bias and residual addition.

The RADV NAVI31 device test exercises two batches, including a partial final batch. It measured two compute submissions, 56 bytes of host writes and 24 bytes of host reads. The split baseline submitted four compute commands for the same input.

The 2048px model has 192 SAM batches across 12 blocks. When all batches select Vulkan, fusion removes 192 compute submissions and one 2.25 GiB copy of the expanded activations in each direction. The up biases account for 2.25 MiB of additional host writes.

## Apple M3 Max measurements

The serial CLI runs used macOS arm64, MoltenVK 1.4.2, the same original BF16 checkpoint, the same `shapes` raster, eight threads and a 384-token budget. Both Rust variants used `release-fast` with `vulkan,parity-trace`. The split control restored the three fusion source files to the previous implementation on the same build base. The pinned PyTorch reference used F32 computation on CPU. Its wall time was 90.24 s, including source verification and output.

| Rust mode | Startup and vision (s) | Prefill (s) | Decode and write (s) | Wall (s) | Vulkan submissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 665.99 | 88.69 | 407.92 | 1162.60 | 0 |
| Split Auto | 283.55 | 63.81 | 419.07 | 766.43 | 409 |
| Fused Auto | 435.97 | 65.57 | 259.04 | 760.58 | 217 |
| Fused strict Vulkan with parity tracing | 645.83 | 69.48 | 346.53 | 1061.85 | 3,529 |

All four CLI runs and PyTorch produced identical SVG bytes. The Auto runs offloaded 24 decoder prefill projections and kept single-token decoder projections on CPU. The strict run also offloaded 3,312 single-token decoder projections and wrote numerical checkpoint traces. With Auto, SAM submissions went from 384 to 192. SAM readback dropped by 2,415,919,104 bytes and host writes by 2,413,559,808 bytes. The median interval between consecutive FFN batch completions within a SAM block fell from 47.39 ms to 10.22 ms across 180 intervals per run. The interval includes command submission, synchronization and host processing.

Other processes saturated this Mac during the comparison. A stack sample of the CPU run spent most active samples in SAM attention's NEON value reduction. The split and fused Auto runs spent substantially different times in vision and decode. Their 5.85 s wall-time difference is a single observation under shared load. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json)

## Split SAM feed-forward projection offload

The initial SAM offload sent the two feed-forward projections to the shared Vulkan linear executor in separate submissions in batches of 1,024 rows. The host applied GELU between submissions. The decoder placed its Q/K/V/O projections on Vulkan in strict mode.

Four runs on the AMD EPYC 9334 / RADV NAVI31 host used the same `release-fast` binary, the original BF16 weights, the `shapes` input, eight threads and strict Vulkan decoding. SAM offload ran in the order off, on, on, off. Both modes used the same logging flags without numeric trace files. All four generated identical SVG bytes.

| Median of two runs | SAM projections on CPU | SAM projections on Vulkan | Change |
| --- | ---: | ---: | ---: |
| Vision wall time | 251.49 s | 233.02 s | −7.3% |
| End-to-end wall time | 312.51 s | 278.30 s | −10.9% |
| Process CPU time | 1,470.93 s | 1,250.97 s | −15.0% |

The host ran other workloads during all four runs. The vision interval spans the vision entry log through the first decoder prefill projection. Decode also varied across runs, so the end-to-end difference includes that variation. Vulkan submitted 384 additional SAM projections and uploaded 24 SAM weights. Tracked peak device allocation went from 204.3 MiB to 275.4 MiB.

To reproduce the comparison, use `--compute vulkan --threads 8 --max-tokens 384` and a fresh `--out` for each run. Set `RMI_COMPUTE_TRACE=1` and `RUST_GPU_SUBMIT_TRACE=1`. Leave `RMI_PARITY_TRACE` unset. Use `RUST_GPU_MIN_OUTPUTS=3145729` for the control run and the default threshold for the enabled run. The threshold applies to Auto, and 3,145,729 exceeds the largest SAM batch output by one element. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json)

## Initial decoder-only offload

One serial CPU CLI run, one serial strict Vulkan CLI run, and the Baidu PyTorch reference ran on the same Linux x86_64 host on December 2, 2026 (Asia/Shanghai). The host used an AMD EPYC 9334 and RADV NAVI31. The three runs used the original BF16 weights, the same `shapes` raster, one image per request, eight CPU threads, and a 384-token budget. Each generated 138 tokens.

| Runtime | Wall time | Vulkan submissions |
| --- | ---: | ---: |
| Rust CPU CLI | 185.11 s | 0 |
| Rust strict Vulkan CLI | 224.73 s | 3,385 |
| Baidu PyTorch ROCm, F32 computation | 26.57 s | — |

The measurements include process startup, model loading and trace output. Rust used `release-fast` with `vulkan,parity-trace`. The PyTorch reference measured 9.34 s for model loading, 3.63 s for vision and 4.62 s for decoding within its wall time.

Rust strict Vulkan took about 21% longer than the CPU run. That Vulkan path handled the decoder's Q/K/V/O projections and returned their values to the host. The 2048px SAM/CLIP vision tower, MoE, attention and F32 KV ran on the CPU. The figures are single runs for this fixture. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json) · [Numerical validation](../../tools/oracle/unlimited_svg/validation.md)
