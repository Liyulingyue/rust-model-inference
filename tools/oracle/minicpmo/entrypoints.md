# MiniCPM-o 4.5 entry-point measurements

Apple M3 Max, macOS 27.3 arm64. The resident runs are from 2026-12-27 (`ea99af22`, then `9f6b8284`). The [earlier measurements](#before-resident-speech-decoding) are from 2026-12-26 (`74ee37e6`). The totals refer to separate campaigns and must not be added together.

[Commands and inputs](README.md) · [Numerical checks and limitations](validation.md) · [Stage timings](performance.json)

## Resident speech decoding

The ten-second microphone fixture uses eight threads, 512 positions, F32 KV and seed 17. The counters below come from separate release CLI processes on the same Apple M3 Max with `RMI_COMPUTE_TRACE=1`. Static uploads count copies to device buffers. They exclude weights read through imported file pages. The runtime allocation counter includes the imported ranges and does not measure physical GPU memory.

| Revision | GGUF | Policy | PCM samples | Submissions | Static upload bytes |
|---|---|---|---:|---:|---:|
| `74ee37e6` | Q4_K_M | Vulkan | 88,320 | 8,821 | 18,181,243,968 |
| `ea99af22` | Q4_K_M | Vulkan | 93,120 | 110 | 206,903,360 |
| `ea99af22` | Q4_K_M | Auto | 93,120 | 98 | 146,888,768 |
| `74ee37e6` | Q8_0 | Vulkan | 78,720 | 8,387 | 21,386,150,976 |
| `ea99af22` | Q8_0 | Vulkan | 78,720 | 105 | 401,938,496 |
| `ea99af22` | Q8_0 | Auto | 78,720 | 95 | 356,866,112 |

On the resident path both GPU policies logged ten microphone submissions, four Conformer, twenty DiT and twelve HiFT operations. The language decoder processed 25 batches on Q4_K_M and 22 on Q8_0. Forced Vulkan also ran 12 and 10 individual projections on the GPU respectively. Both CPU runs had zero device submissions. All six replays matched the independent ten control decisions and the complete text and control ID sequences. Speech sampling can produce different durations for the same text.

### Reading, cloning and spoken replies

The following release checks used `ea99af22`. The two language files, three policies and seven S3 formats give 42 configurations for the Samantha reference. Each configuration includes a CLI reading, a WAV response and a streamed PCM response. With F32 S3, the same six language and policy combinations also cover two unconditioned readings, a second speaker (Daniel), and spoken replies to text, image, audio and video inputs.

| Language | Policy | Hello | Default | Samantha | Daniel | Text reply | Image reply | Audio reply | Video reply |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 39,360 | 68,160 | 56,640 | 71,040 | 61,440 | 24,960 | 95,040 | 24,960 |
| Q4_K_M | Vulkan | 40,320 | 69,120 | 65,280 | 65,280 | 64,320 | 24,960 | 97,920 | 24,960 |
| Q4_K_M | Auto | 40,320 | 69,120 | 65,280 | 65,280 | 64,320 | 24,960 | 97,920 | 24,960 |
| Q8_0 | CPU | 40,320 | 83,520 | 59,520 | 79,680 | 60,480 | 24,960 | 95,040 | 24,960 |
| Q8_0 | Vulkan | 34,560 | 82,560 | 61,440 | 69,120 | 64,320 | 24,960 | 95,040 | 24,960 |
| Q8_0 | Auto | 34,560 | 93,120 | 62,400 | 69,120 | 64,320 | 24,960 | 95,040 | 24,960 |

Counts are 24 kHz mono samples. The six alternate S3 exports (BF16, F16, Q8_0, Q6_K, Q5_K and Q4_K) each produced the same sample count as F32 in their row. This does not imply identical waveforms between S3 formats. Four reading cases plus four spoken replies in each F32 row and the 36 additional clone checks yielded 84 CLI outputs. All 168 same-configuration comparisons had relative L2 of zero. Spoken replies used JSON and SSE, with matching IDs and speech-code counts. Both the image and video replies were “Red” with 26 speech codes in every row.

The server rejected all 18 malformed requests with HTTP 400. The cases were an excessive speech-code limit, a malformed reference audio clip and a request for a reference voice with audio output disabled. The ordinary Qwen3-0.6B controls retained the “Paris” answer and the “Four” choice under Q4_0 and Q4_K_M on CPU, Auto and Vulkan. CLI and HTTP choice probabilities matched the previous version within 0.00001.

### Offline understanding and scoring

Each of the six configurations above ran 18 checks. The CLI and HTTP each answered and scored a text, image, audio and video prompt. Text and image also ran over SSE. All 108 checks passed. The answers gave the first five primes, identified both visual inputs as red and transcribed “yellow umbrella” and “seven dollars”. All 48 choice requests selected the expected option. The transcriptions varied in their introductory text.

The 54 device logs include eight CLI processes and one server per configuration. Both GPU policies used the resident decoder, the clip encoder for audio and the vision encoder for images and video. CPU recorded zero Vulkan submissions.

### Duplex replay and KV format

On `ea99af22`, all six configurations matched the independent F16 KV references at every decision. Q4_K_M matched all 24 IDs and Q8_0 all 21. The CLI and WebSocket outputs agreed even though lengths varied across policies. The six cancellation checks on the `/v1/duplex` alias also passed. Repeating with F32 KV and greedy speech sampling retained the reference text and control IDs. The two sets of six CLI and WebSocket pairs and 36 F16 KV transport comparisons for a short reading, a clone and a spoken image answer all had relative L2 of zero.

The [English and Mandarin questions](README.md#live-server-comparison) each ran on both language files and all three policies with F32 KV. Each configuration produced ten matching per-second decisions and the full reference ID lists. The English answer was “The yellow umbrella costs seven dollars.” (21 IDs, including control tokens). The Mandarin answer was “这把黄色雨伞的价格是七元。” (24 IDs). All twelve CLI and WebSocket pairs had 78,720 samples per output and zero relative L2 within each pair.

Adding a reference voice or an image changes the conditioning prefix. The following measurements use the original statement from the ten-second replay and an independent reference for each prefix. The table counts the ten listen/speak decisions separately from the complete per-frame ID lists. The first difference uses one-based input units and draws.

| Language | Extra input | Policy | Decisions | IDs produced / expected | First difference | Rust ID / reference ID |
|---|---|---|---:|---:|---|---|
| Q4_K_M | Voice | All three | 8/10 | 27 / 27 | 4, 1 | 151706 / 151705 |
| Q4_K_M | Image | All three | 9/10 | 26 / 29 | 5, 2 | 11201 / 35439 |
| Q4_K_M | Both | All three | 9/10 | 27 / 28 | 5, 5 | 576 / 151718 |
| Q8_0 | Both | CPU | 9/10 | 28 / 27 | 5, 5 | 151718 / 576 |
| Q8_0 | Both | Auto, Vulkan | 10/10 | 27 / 27 | None | All IDs matched |

All twelve outputs mentioned Tuesday, a yellow umbrella and seven dollars. On Q4_K_M with voice only, the model spoke one unit earlier and returned to listening one unit earlier. Equal total ID counts in that row hide a [change in the sequence](validation.md#first-different-decisions).

Across the release checks above, the 168 reading and reply pairs, 48 KV and sampling pairs, twelve question pairs and twelve extra-input pairs gave **240 transport comparisons**. All had matching lengths and zero relative L2 within a configuration. These comparisons check transport and repeatability. The independent references measure agreement with the original models.

### Speaker checks

The original CAM++ encoder compared each generated WAV against both reference voices. We resampled to 16 kHz, normalized the speaker vectors and subtracted the other reference's cosine similarity from the requested reference's similarity. The two references had a cosine similarity of 0.5332 to one another.

| Requested voice | Clips | Minimum margin | Median margin | Maximum margin |
|---|---:|---:|---:|---:|
| Samantha, reading with seven S3 formats | 42 | 0.2323 | 0.2957 | 0.3285 |
| Daniel, reading with F32 S3 | 6 | 0.3779 | 0.4113 | 0.4649 |
| Samantha, duplex with voice or voice and image | 9 | 0.3584 | 0.3925 | 0.4254 |

All 57 clips scored higher against the requested voice. This is a two-speaker check using synthetic macOS voices. It does not measure listener preference or robustness to noisy recordings.

### Checking the words in the generated WAVs

On `ea99af22` we sent the completed WAVs back through the CPU audio chat endpoint at temperature zero. The recognizer uses the same model family. We transcribed each distinct WAV once per group and counted the output configurations it covered. The English checks ignore punctuation, case and any introductory text. Q4_K_M recovered “The little red train arrived at the station” from all 54 readings (42 distinct WAVs).

| Source | Target in the transcript | Q4_K_M recognizer | Q8_0 recognizer |
|---|---|---:|---:|
| Short reading | Hello world | 6/6 | 6/6 |
| Text reply | Hello | 6/6 | 6/6 |
| Image and video reply | Red | 0/12 | 0/12 |
| Spoken transcription | Yellow umbrella | 3/6 | 6/6 |
| Duplex statement | Yellow umbrella | 6/6 | 6/6 |
| Duplex with extra inputs | Yellow umbrella costs seven dollars | 12/12 | 12/12 |
| Duplex English question | The yellow umbrella costs seven dollars | 6/6 | 6/6 |
| Duplex Mandarin question | 这把黄色雨伞的价格是七元 | 4/6 | 0/6 |

Both recognizers wrote “read” for the three distinct one-word recordings. Listening to each yielded a single /rɛd/ sound. The Q4_K_M recognizer returned audio labels for three spoken transcriptions. All three clips contained the Tuesday and umbrella sentence on playback. Appending 0.5 s of silence to the recognizer input recovered “yellow umbrella” in all six with both recognizers. The table preserves the original results.

For Mandarin, Q4_K_M recovered “七元” in all six. Q8_0 recovered “七元” in five, writing “七” for the Q4_K_M CPU output. Most full-sentence misses changed “这把” to “该把”. These checks are separate from the per-frame ID matches and the identical packet contents across transports.

### Three turns with an interruption

The `ea99af22` server received 1,601 packets at 20 ms intervals, with flow control at twelve queued seconds. The client cancelled the second response upon receiving its first PCM packet, then finished the recording and drained the socket. Each of the twelve sessions produced 33 decisions, `response.done` for responses 1 and 3, a single `response.cancelled` for response 2 and no further deltas for that response.

| Language | Policy | 512 positions (s) | Cancel ack (ms) | 128 positions (s) | Cancel ack (ms) | Pauses at 128 |
|---|---|---:|---:|---:|---:|---:|
| Q4_K_M | CPU | 47.372 | 0.14 | 55.177 | 0.27 | 8 |
| Q4_K_M | Vulkan | 32.412 | 0.17 | 32.372 | 0.14 | 0 |
| Q4_K_M | Auto | 32.414 | 0.16 | 32.376 | 0.13 | 0 |
| Q8_0 | CPU | 38.296 | 0.35 | 60.207 | 0.95 | 1 |
| Q8_0 | Vulkan | 32.395 | 0.15 | 32.367 | 0.24 | 0 |
| Q8_0 | Auto | 32.461 | 0.14 | 32.364 | 0.17 | 0 |

Each column gives one trial per configuration with compute tracing enabled. The clock runs from `session.updated` to `session.closed`. No client paused at 512 positions. The 128-position run exercises whole-unit eviction and replay. Output wording and length varied. Cancel acknowledgement measures the local protocol round trip. A player still needs to discard audio queued for the cancelled response.

### Q8 shader recheck

The `9f6b8284` release reproduced all six ten-second replay PCM streams from `ea99af22`, with unchanged submission and static upload counters. Q8_0 on Vulkan and Auto passed a further 36 offline checks and 54 audio comparisons. These included F32 S3 reading and cloning, spoken answers, F16 KV, greedy speech, both languages' questions and the combined voice and image input. The per-frame IDs, text, PCM and packet order matched across revisions. The six alternate S3 conversions were measured on `ea99af22`.

We repeated all twelve interruption sessions under concurrent load. All produced 33 decisions, cancelled response 2 and completed responses 1 and 3 without an `incomplete` flag. Seven sessions announced the second response before the first finished rendering. Clients must match events by response ID. Five sessions paused input. Eleven runs started with another inference or compiler process active. In this sweep Vulkan took 44.92–58.95 s to drain, versus 34.46–49.98 s on CPU.

The input frame at cancellation depends on when the first PCM packet arrives. In nine sessions the two revisions produced different decisions after the earlier cancellation point. Eight third responses differed in PCM. For example, Q4_K_M Vulkan with 512 positions acknowledged the cancellation after 17 decisions in the earlier run and 30 under load. Delayed audio can leave the listener several input units ahead of playback.

We then [held the cancellation point fixed](README.md#three-turn-interruption) after decision 18 and used greedy speech. The two builds ran both language files on Vulkan and Auto at 512 and 128 positions, for 16 sessions. All cancelled response 2 after exactly 24,000 samples and completed responses 1 and 3. Within each of the eight pairs the text and all 33 decision records matched. At 512 positions these contained 70 IDs for Q4_K_M and 71 for Q8_0. At 128 positions both contained 82. All 16 completed-response waveform comparisons had relative L2 of zero. This test controls input order and does not measure real-time performance.

## Before resident speech decoding

This section and the tables below cover the earlier `74ee37e6` run only. Its 163 CLI-to-HTTP PCM comparisons and 55 two-voice checks (42 + 6 + 7) predate the 168 and 57 checks in the resident run above.

The following tables record the projection-only baseline at `74ee37e6`. The device submission counts and latencies apply to that revision.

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
