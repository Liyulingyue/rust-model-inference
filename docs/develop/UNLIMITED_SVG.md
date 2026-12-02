# Unlimited-SVG performance

## Fused SAM feed-forward offload

When both projections select Vulkan, each batch records the up projection, bias and GELU, and down projection in a single submission. The expanded activation stays in the device arena. Rust reads the final projection for the down bias and residual addition.

The RADV NAVI31 device test exercises two batches, including a partial final batch. It measured two compute submissions, 56 bytes of host writes and 24 bytes of host reads. The split baseline submitted four compute commands for the same input.

The 2048px model has 192 SAM batches across 12 blocks. When all batches select Vulkan, fusion removes 192 compute submissions and one 2.25 GiB copy of the expanded activations in each direction. The up biases account for 2.25 MiB of additional host writes.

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

Rust strict Vulkan took about 21% longer than the CPU run. Vulkan handles only the decoder's Q/K/V/O projections and returns their values to the host. The 2048px SAM/CLIP vision tower, MoE, attention and F32 KV run on the CPU. The figures are single runs for this fixture. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json) · [Numerical validation](../../tools/oracle/unlimited_svg/validation.md)
