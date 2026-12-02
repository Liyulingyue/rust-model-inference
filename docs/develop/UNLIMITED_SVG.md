# Unlimited-SVG performance

One serial CPU CLI run, one serial strict Vulkan CLI run, and the Baidu PyTorch reference ran on the same Linux x86_64 host on December 2, 2026 (Asia/Shanghai). The host used an AMD EPYC 9334 and RADV NAVI31. The three runs used the original BF16 weights, the same `shapes` raster, one image per request, eight CPU threads, and a 384-token budget. Each generated 138 tokens.

| Runtime | Wall time | Vulkan submissions |
| --- | ---: | ---: |
| Rust CPU CLI | 185.11 s | 0 |
| Rust strict Vulkan CLI | 224.73 s | 3,385 |
| Baidu PyTorch ROCm, F32 computation | 26.57 s | — |

The measurements include process startup, model loading and trace output. Rust used `release-fast` with `vulkan,parity-trace`. The PyTorch reference measured 9.34 s for model loading, 3.63 s for vision and 4.62 s for decoding within its wall time.

Rust strict Vulkan took about 21% longer than the CPU run. Vulkan handles only the decoder's Q/K/V/O projections and returns their values to the host. The 2048px SAM/CLIP vision tower, MoE, attention and F32 KV run on the CPU. The figures are single runs for this fixture. [Machine-readable measurements](../../tools/oracle/unlimited_svg/performance.json) · [Numerical validation](../../tools/oracle/unlimited_svg/validation.md)
