# MiniCPM-o 4.5 entry-point measurements

[Commands and inputs](README.md) · [Numerical checks and limitations](validation.md) · [Stage timings](performance.json)

Apple M3 Max, macOS 27.3 arm64. Eight compute threads, release build with Vulkan, 512 positions, F32 KV, batch one, seed 17. The first column names the language GGUF. The other components are the published F16 projectors and TTS bundle plus F32 Token2Wav. The indicated precision applies to the 36 exported S3 matrices. All listed rows were implemented and exercised on the CLI and server. The [validation report](validation.md) lists unsuccessful and unverified cases separately.

Samples are 24 kHz mono. Each count applies to CLI and corresponding responses on the same policy. JSON and SSE agreed on text, token IDs, speech-code and sample counts. The maximum relative L2 of decoded PCM between the CLI and matching transports was 0. The limit was 0.10. Free continuations can differ across devices, quantizations and voices.

Every trace column starts with the maximum cumulative submission counter in a single CLI process. Subsequent numbers are the counts of Vulkan dispatch log entries during the indicated HTTP requests, in order. CPU uses the host throughout. Positive counts for Auto and Vulkan show device work in a mixed host and device pipeline. The two counters have different units. Timings are individual wall seconds under varying concurrent load, including tracing, with model load included only for CLI. Compare the stage medians in the validation report for timings collected one process at a time.

## Default reading, second voice and short input

The default and Daniel readings use “The little red train arrived at the station.” and temperature 0.8. The short reading uses “Hello, world!” at temperature zero. All use the 96-code cap. For the default reading the trace also includes a raw PCM streaming request.

| GGUF | Policy | Case | Samples | CLI / WAV [/ PCM] | CLI s | WAV s |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | Default | 68,160 | 0 / 0 / 0 | 4.79 | 8.14 |
| Q4_K_M | CPU | Daniel | 71,040 | 0 / 0 | 10.33 | 10.37 |
| Q4_K_M | CPU | Hello, world! | 39,360 | 0 / 0 | 3.12 | 2.47 |
| Q4_K_M | Auto | Default | 67,200 | 1852 / 1845 / 1845 | 25.69 | 35.37 |
| Q4_K_M | Auto | Daniel | 68,160 | 2872 / 2865 | 86.59 | 53.18 |
| Q4_K_M | Auto | Hello, world! | 39,360 | 1172 / 1168 | 28.08 | 36.21 |
| Q4_K_M | Vulkan | Default | 68,160 | 2033 / 2026 / 2026 | 32.73 | 19.81 |
| Q4_K_M | Vulkan | Daniel | 68,160 | 3055 / 3048 | 82.20 | 74.94 |
| Q4_K_M | Vulkan | Hello, world! | 39,360 | 1339 / 1335 | 22.49 | 49.46 |
| Q8_0 | CPU | Default | 83,520 | 0 / 0 / 0 | 11.77 | 22.36 |
| Q8_0 | CPU | Daniel | 79,680 | 0 / 0 | 9.94 | 16.94 |
| Q8_0 | CPU | Hello, world! | 40,320 | 0 / 0 | 4.16 | 2.37 |
| Q8_0 | Auto | Default | 86,400 | 2360 / 2350 / 2350 | 39.08 | 30.07 |
| Q8_0 | Auto | Daniel | 77,760 | 2872 / 2865 | 54.58 | 54.10 |
| Q8_0 | Auto | Hello, world! | 40,320 | 1172 / 1168 | 19.84 | 11.19 |
| Q8_0 | Vulkan | Default | 83,520 | 2583 / 2573 / 2573 | 66.79 | 18.16 |
| Q8_0 | Vulkan | Daniel | 77,760 | 3055 / 3048 | 55.56 | 38.87 |
| Q8_0 | Vulkan | Hello, world! | 40,320 | 1339 / 1335 | 16.12 | 27.21 |

## Cloned reading with each S3 export

Same sentence and budget, Samantha reference, CLI WAV, HTTP WAV and streamed PCM. The F32 rows come from the same server runs as the other modalities. Each other export used its own server process.

| GGUF | Policy | S3 | Samples | CLI / WAV / PCM | CLI s | WAV s | PCM s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | F32 | 56,640 | 0 / 0 / 0 | 9.24 | 11.38 | 8.72 |
| Q4_K_M | Auto | F32 | 64,320 | 2857 / 2850 / 2850 | 81.04 | 84.11 | 55.27 |
| Q4_K_M | Vulkan | F32 | 64,320 | 3055 / 3048 / 3048 | 102.57 | 61.16 | 87.48 |
| Q8_0 | CPU | F32 | 59,520 | 0 / 0 / 0 | 8.73 | 9.75 | 10.42 |
| Q8_0 | Auto | F32 | 69,120 | 2871 / 2864 / 2864 | 41.81 | 80.53 | 50.73 |
| Q8_0 | Vulkan | F32 | 69,120 | 3055 / 3048 / 3048 | 64.30 | 30.58 | 56.42 |
| Q4_K_M | CPU | F16 | 56,640 | 0 / 0 / 0 | 26.83 | 27.69 | 33.57 |
| Q4_K_M | CPU | BF16 | 56,640 | 0 / 0 / 0 | 31.16 | 29.90 | 35.40 |
| Q4_K_M | CPU | Q8_0 | 56,640 | 0 / 0 / 0 | 25.75 | 40.60 | 31.63 |
| Q4_K_M | CPU | Q4_K | 56,640 | 0 / 0 / 0 | 20.35 | 13.84 | 14.15 |
| Q4_K_M | CPU | Q5_K | 56,640 | 0 / 0 / 0 | 10.34 | 9.91 | 16.00 |
| Q4_K_M | CPU | Q6_K | 56,640 | 0 / 0 / 0 | 13.57 | 10.93 | 12.71 |
| Q4_K_M | Auto | F16 | 64,320 | 2857 / 2850 / 2850 | 80.71 | 109.15 | 99.24 |
| Q4_K_M | Auto | BF16 | 64,320 | 2857 / 2850 / 2850 | 101.66 | 91.17 | 75.89 |
| Q4_K_M | Auto | Q8_0 | 64,320 | 2857 / 2850 / 2850 | 111.24 | 113.28 | 90.36 |
| Q4_K_M | Auto | Q4_K | 64,320 | 2857 / 2850 / 2850 | 114.80 | 89.25 | 117.26 |
| Q4_K_M | Auto | Q5_K | 64,320 | 2857 / 2850 / 2850 | 78.76 | 74.40 | 64.65 |
| Q4_K_M | Auto | Q6_K | 64,320 | 2857 / 2850 / 2850 | 97.81 | 100.89 | 84.14 |
| Q4_K_M | Vulkan | F16 | 64,320 | 3055 / 3048 / 3048 | 128.28 | 131.00 | 83.14 |
| Q4_K_M | Vulkan | BF16 | 64,320 | 3055 / 3048 / 3048 | 68.16 | 63.95 | 68.59 |
| Q4_K_M | Vulkan | Q8_0 | 64,320 | 3055 / 3048 / 3048 | 140.23 | 132.62 | 153.23 |
| Q4_K_M | Vulkan | Q4_K | 64,320 | 3055 / 3048 / 3048 | 119.76 | 131.40 | 78.12 |
| Q4_K_M | Vulkan | Q5_K | 64,320 | 3055 / 3048 / 3048 | 77.86 | 107.10 | 96.92 |
| Q4_K_M | Vulkan | Q6_K | 64,320 | 3055 / 3048 / 3048 | 106.18 | 125.04 | 161.72 |
| Q8_0 | CPU | F16 | 59,520 | 0 / 0 / 0 | 27.98 | 20.41 | 31.94 |
| Q8_0 | CPU | BF16 | 59,520 | 0 / 0 / 0 | 32.87 | 27.27 | 34.58 |
| Q8_0 | CPU | Q8_0 | 59,520 | 0 / 0 / 0 | 22.75 | 19.35 | 8.90 |
| Q8_0 | CPU | Q4_K | 59,520 | 0 / 0 / 0 | 16.14 | 15.70 | 18.56 |
| Q8_0 | CPU | Q5_K | 59,520 | 0 / 0 / 0 | 12.56 | 7.20 | 6.79 |
| Q8_0 | CPU | Q6_K | 59,520 | 0 / 0 / 0 | 7.04 | 7.28 | 7.95 |
| Q8_0 | Auto | F16 | 69,120 | 2871 / 2864 / 2864 | 66.73 | 105.44 | 74.34 |
| Q8_0 | Auto | BF16 | 69,120 | 2871 / 2864 / 2864 | 47.35 | 31.34 | 33.13 |
| Q8_0 | Auto | Q8_0 | 69,120 | 2871 / 2864 / 2864 | 85.73 | 78.58 | 81.86 |
| Q8_0 | Auto | Q4_K | 69,120 | 2871 / 2864 / 2864 | 37.88 | 29.25 | 27.83 |
| Q8_0 | Auto | Q5_K | 69,120 | 2871 / 2864 / 2864 | 26.28 | 27.72 | 29.96 |
| Q8_0 | Auto | Q6_K | 69,120 | 2871 / 2864 / 2864 | 39.76 | 42.29 | 36.44 |
| Q8_0 | Vulkan | F16 | 69,120 | 3055 / 3048 / 3048 | 67.86 | 49.17 | 65.70 |
| Q8_0 | Vulkan | BF16 | 69,120 | 3055 / 3048 / 3048 | 53.58 | 38.33 | 55.68 |
| Q8_0 | Vulkan | Q8_0 | 69,120 | 3055 / 3048 / 3048 | 67.14 | 60.16 | 54.56 |
| Q8_0 | Vulkan | Q4_K | 69,120 | 3055 / 3048 / 3048 | 37.52 | 35.68 | 31.33 |
| Q8_0 | Vulkan | Q5_K | 69,120 | 3055 / 3048 / 3048 | 26.14 | 29.64 | 29.09 |
| Q8_0 | Vulkan | Q6_K | 69,120 | 3055 / 3048 / 3048 | 41.77 | 38.27 | 41.59 |

## Spoken answers

The prompt asks for an English greeting, the color of an image or video, or an English transcription. The CLI writes text and WAV. The server returns JSON or SSE on the audio or video chat route. Both the text and speech decoders use greedy sampling for these replies.

| GGUF | Policy | Input | Text tokens | Speech codes | Samples | CLI / JSON / SSE |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | text | 9 | 60 | 61,440 | 0 / 0 / 0 |
| Q4_K_M | CPU | image | 1 | 26 | 24,960 | 0 / 0 / 0 |
| Q4_K_M | CPU | audio | 11 | 95 | 95,040 | 0 / 0 / 0 |
| Q4_K_M | CPU | video | 1 | 26 | 24,960 | 0 / 0 / 0 |
| Q4_K_M | Auto | text | 9 | 60 | 61,440 | 1694 / 1687 / 1687 |
| Q4_K_M | Auto | image | 1 | 26 | 24,960 | 1121 / 1120 / 1120 |
| Q4_K_M | Auto | audio | 11 | 93 | 93,120 | 2522 / 2512 / 2512 |
| Q4_K_M | Auto | video | 1 | 26 | 24,960 | 1121 / 1120 / 1120 |
| Q4_K_M | Vulkan | text | 9 | 60 | 61,440 | 3185 / 3178 / 3178 |
| Q4_K_M | Vulkan | image | 1 | 26 | 24,960 | 1390 / 1389 / 1389 |
| Q4_K_M | Vulkan | audio | 11 | 93 | 93,120 | 4315 / 4305 / 4305 |
| Q4_K_M | Vulkan | video | 1 | 26 | 24,960 | 1390 / 1389 / 1389 |
| Q8_0 | CPU | text | 9 | 59 | 60,480 | 0 / 0 / 0 |
| Q8_0 | CPU | image | 1 | 26 | 24,960 | 0 / 0 / 0 |
| Q8_0 | CPU | audio | 10 | 95 | 95,040 | 0 / 0 / 0 |
| Q8_0 | CPU | video | 1 | 26 | 24,960 | 0 / 0 / 0 |
| Q8_0 | Auto | text | 9 | 59 | 60,480 | 1694 / 1687 / 1687 |
| Q8_0 | Auto | image | 1 | 26 | 24,960 | 1121 / 1120 / 1120 |
| Q8_0 | Auto | audio | 10 | 95 | 95,040 | 2522 / 2512 / 2512 |
| Q8_0 | Auto | video | 1 | 26 | 24,960 | 1121 / 1120 / 1120 |
| Q8_0 | Vulkan | text | 9 | 59 | 60,480 | 3185 / 3178 / 3178 |
| Q8_0 | Vulkan | image | 1 | 26 | 24,960 | 1390 / 1389 / 1389 |
| Q8_0 | Vulkan | audio | 10 | 95 | 95,040 | 4171 / 4161 / 4161 |
| Q8_0 | Vulkan | video | 1 | 26 | 24,960 | 1390 / 1389 / 1389 |

## Duplex

Each replay sends ten one-second microphone units. The WebSocket client splits the audio into unequal packets and enqueues them without pacing. Times are measured from client startup. The last column measures the delay between response creation and the first audio delta.

| GGUF | Policy | Samples | CLI / WS | CLI s | WS s | First decision s | First audio s | After creation s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | CPU | 97,920 | 0 / 0 | 10.97 | 13.42 | 0.97 | 5.99 | 2.06 |
| Q4_K_M | Auto | 96,000 | 5496 / 5486 | 86.03 | 100.06 | 8.96 | 61.69 | 20.75 |
| Q4_K_M | Vulkan | 88,320 | 8821 / 8811 | 95.60 | 97.43 | 19.90 | 71.24 | 15.96 |
| Q8_0 | CPU | 78,720 | 0 / 0 | 9.27 | 22.36 | 1.05 | 11.00 | 4.14 |
| Q8_0 | Auto | 78,720 | 4656 / 4646 | 47.74 | 24.01 | 3.04 | 11.96 | 1.24 |
| Q8_0 | Vulkan | 78,720 | 8387 / 8377 | 54.59 | 45.17 | 24.90 | 37.71 | 6.70 |

The WebSocket cancellation probe used the duplex alias on each server. The server submission counter covers all requests in that process, including additional edge cases on Q4_K_M CPU.

| GGUF | Policy | Server submissions | Vulkan log entries on cancel replay |
| --- | --- | --- | --- |
| Q4_K_M | CPU | 0 | 0 |
| Q4_K_M | Auto | 35398 | 3496 |
| Q4_K_M | Vulkan | 50082 | 6090 |
| Q8_0 | CPU | 0 | 0 |
| Q8_0 | Auto | 35566 | 3460 |
| Q8_0 | Vulkan | 49596 | 5226 |
