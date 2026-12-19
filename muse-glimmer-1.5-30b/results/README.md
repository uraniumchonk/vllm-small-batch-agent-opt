# Muse Glimmer 1.5 30B results

Every number below was recounted from the raw measurement files or operational check records of **2026-12-19** and **2026-12-20** on **2× RTX 3090 (TP2 over PCIe P2P, no NVLink, 300 W unlocked, Ryzen 9 5900X)**.

Rig and flags: [`muse-glimmer-1.5-30b/README.md`](../README.md#test-rig) · Patch cards: [vLLM](../vllm/pr71659-23ead69/README.md) · [LMCache](../lmcache/v0.5.6/README.md)

[Step ladder](#step-time-by-optimization-stage-2026-12-19) · [Small turns](#small-agent-turns-on-long-cached-contexts-2026-12-19) · [Mixed load](#mixed-load-anti-stall--eight-agent-replay-2026-12-19) · [3-gen typev2](#three-generations-on-typev2-2026-11-28-12-11-12-19) · [Drafting](#whole-draft-vocabulary--adaptive-draft-counts-2026-12-19) · [Agent &amp; SWA](#real-agent-workload-swa-eviction--lmcache-2026-12-19) · [Media &amp; stress](#pictures-long-videos--pool-full-stress-2026-12-19) · [Quality &amp; abl](#quality-checks--uncensored-switch-2026-12-19--12-20)

---

## Step time by optimization stage (2026-12-19)

Shared 3,190-token prefix, official sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`), DFlash-2 drafter, FP8 global KV. Because accepted tokens/step move between 2.05 and 2.90 with sampled text, stages are compared by **ms per step**. The last column is the whole batch at 8 requests.

| ms per step | 1 request | 4 requests | 8 requests | tok/s at 8 |
|---|---:|---:|---:|---:|
| First two-card setup | 20.52 | 25.37 | 29.16 | 537.8 |
| + draft block sized to the step | 20.33 | 23.95 | 24.12 | 653.0 |
| + attention plans without a GPU wait | 17.62 | 21.32 | 21.38 | 710.8 |
| + fused block end | 16.72 | 20.57 | 20.68 | 749.1 |
| + merged QKV and output gate | 16.26 | 19.92 | 20.10 | 765.7 |
| + 8-bit PCIe exchange | 15.90 | 19.01 | 19.45 | 737.6 |
| + top-64 head on each card | 15.55 | 18.64 | 18.74 | 861.6 |
| **+ own drafter attention, live** | **15.43** | **18.44** | **18.51** | **813.9** |
| + 64K draft head, v1 to v3 | 15.08 | 18.05 | 18.00 | 835.9 |
| + LMCache, pictures and video | 15.18 | 18.18 | 18.22 | 792.9 |

Checks on the way: the plans without a GPU wait gave equal output on 1,080 batches, the top-64 head kept the same token sets on 8,291 rows, and the 8-bit exchange of 32 rows fell from 21.6 to 15.1 µs. The fused block end covers exchange, uncensored switch, norms and residual. The first setup already had the Marlin plans and the copy-engine all-reduce.

**Longer contexts**, same day, one shared prefix per row:

| ms per step | Context | 1 request | 4 requests | 8 requests |
|---|---:|---:|---:|---:|
| First two-card setup | 3,190 | 20.52 | 25.37 | 29.16 |
| First two-card setup | 60,721 | 21.16 | 27.34 | 31.74 |
| **Live kernels** | 60,721 | 16.55 | 20.81 | 21.50 |
| v1, 64K draft head | 105,131 | 17.13 | 21.67 | 24.02 |
| v1, LMCache and media | 91,638 | 16.96 | 21.99 | 23.25 |

The same runs in tok/s, for the whole batch at 4 and 8 requests:

| tok/s | Context | 1 request | 4 requests | 8 requests | Cold prompt | Read at |
|---|---:|---:|---:|---:|---:|---:|
| First two-card setup | 3,190 | 125.6 | 377.5 | 537.8 | 0.97&nbsp;s | 3,287 |
| First two-card setup | 60,721 | 100.2 | 320.4 | 487.9 | 20.66&nbsp;s | 2,938 |
| **Live kernels** | 60,721 | 123.7 | 408.1 | 623.9 | 20.18&nbsp;s | 3,008 |
| v1, 64K draft head | 105,131 | 155.8 | 424.2 | 590.8 | 38.69&nbsp;s | 2,718 |
| v1, LMCache and media | 91,638 | 125.1 | 327.8 | 528.1 | 33.04&nbsp;s | 2,774 |

- **Cold prefill at 148,967 tokens (v4 live, entrance probe):** **59.0 s** (`2,526 tok/s`; 105,131 tokens above: `38.7 s`, `2,718 tok/s`). A 128K cold prompt was not measured directly (`~49–51 s` interpolated, almost 4× slower than 35B's `13 s` at 131K).
- **KV pool growth across versions:** text-only tuned build 2,127,228 tokens (8.11 × 262K); with 32 or 64 pictures 1,930,364 (7.36×); v1 with LMCache &amp; 24 decode graphs 1,841,160 (7.02×); **v2–v4 live** with 11–14 decode graphs **1,935,149 tokens** (7.38 × 262K; 3.4× the 35B's 562,153).

---

## Small agent turns on long cached contexts (2026-12-19)

**Direct to the engine.** First token in ms, median and p90, five turns per agent. v1.1 matches prefixes on a grid of 512 tokens, v2 up to the last equal token (`VLLM_MEOW_SWA_PARTIAL=1`):

| Chat | Agents | New tokens | v1.1 | v1.1 p90 | v2 | v2 p90 | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16K | 1 | 40 | 114.4 | 188.8 | **35.9** | 44.9 | −68.6% |
| 16K | 1 | 130 | 207.1 | 250.6 | **84.5** | 90.3 | −59.2% |
| 16K | 4 | 40 | 448.0 | 612.6 | **119.1** | 138.6 | −73.4% |
| 16K | 4 | 130 | 663.5 | 914.4 | **273.5** | 328.5 | −58.8% |
| 16K | 8 | 40 | 567.1 | 987.3 | **192.1** | 219.9 | −66.1% |
| 16K | 8 | 130 | 958.0 | 1,690.1 | **442.6** | 503.6 | −53.8% |
| 64K | 1 | 40 | 146.1 | 227.0 | **56.7** | 58.6 | −61.2% |
| 64K | 1 | 130 | 296.4 | 541.3 | **109.1** | 122.4 | −63.2% |
| 64K | 4 | 40 | 435.9 | 711.4 | **173.0** | 205.3 | −60.3% |
| 64K | 4 | 130 | 688.0 | 1,145.9 | **345.1** | 375.0 | −49.8% |
| 160K | 1 | 40 | 218.9 | 443.3 | **98.7** | 113.1 | −54.9% |
| 160K | 1 | 130 | 329.5 | 417.2 | **164.4** | 186.7 | −50.1% |

**Through the production entrance.** First token in ms at 1 request, medians of 4 to 8 turns; the new tokens vary by one. v3 remembers hashes, tokens and templates on the host, v4 adds an outside token counter:

| Chat | New tokens | Engine, v1.1 | Entrance, v1.1 | Entrance, v3 | Entrance, v4 |
|---|---:|---:|---:|---:|---:|
| 16K | 45 | 198.2 | 239.3 | 62.0 | **40.0** |
| 16K | 135 | 198.8 | 198.7 | 109.8 | **87.1** |
| 16K | 415 | — | — | — | **179.9** |
| 64K | 45 | 244.5 | 345.4 | 77.5 | **50.5** |
| 64K | 135 | 281.8 | 402.3 | 134.0 | **102.7** |
| 64K | 415 | — | — | — | **209.2** |
| 160K | 45 | — | — | 140.1 | **75.6** |
| 160K | 135 | — | — | 190.6 | **139.9** |
| 160K | 415 | — | — | — | **275.9** |

- The chats in the entrance table held 15.1–21.0K, 59.8–65.9K and 149.1–155.1K tokens.
- Direct to the engine, the memory of v3 brings 45 new tokens from 36.0 to 32.9 ms on the 16K chat, from 46.2 to 36.0 on 64K and from 67.1 to 48.5 on 160K; medians of 8 turns.

---

## Mixed-load anti-stall &amp; eight-agent replay (2026-12-19)

**Test 1, `mix_load`: short turns and two decoding chats beside a cold 48K prompt.** The prompt is read in steps, with decode rounds in between. Turns and decode gaps in ms, the gap as p90. No steps is v1.1, the bold row is v2 to v4:

| Steps of | Rounds | 48K prompt | Short turn | p90 | Max | Gap | Max | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| none | 0 | 16.7&nbsp;s | 13,744 | 15,995 | 15,995 | 1,399 | 1,486 | 4 |
| 2,048 | 0 | 17.7&nbsp;s | 1,108 | 1,241 | 1,294 | 717 | 768 | 11 |
| **2,048** | **3** | **18.7&nbsp;s** | **523** | **747** | **772** | **654** | **756** | **13** |
| 1,024 | 0 | 19.9&nbsp;s | 671 | 832 | 875 | 417 | 428 | 13 |
| 1,024 | 3 | 21.9&nbsp;s | 289 | 454 | 458 | 385 | 422 | 15 |
| 1,024 | 6 | 24.1&nbsp;s | 259 | 497 | 504 | 370 | 421 | 16 |
| 512 | 2 | 24.2&nbsp;s | 128 | 259 | 261 | 216 | 227 | 16 |

Without steps only 4 short turns fitted beside the prompt. They waited 11.5, 13.0, 14.5 and 16.0 s.

**Test 2, `stall`: a short turn every 0.4 s beside one long arrival.** v4 also reads a prompt in steps of 2,048 when it is alone, and picks the next step up to 50 ms late. Turns in ms:

| Beside | Version | Short turn | p90 | Max | Long prompt |
|---|---|---:|---:|---:|---:|
| 48K of cold text | v3 | 1,230 | 2,620 | 3,369 | 15.3&nbsp;s |
| 48K of cold text | + long prompt in steps | 530 | 1,267 | 1,391 | — |
| 48K of cold text | **+ 50 ms late pick, v4** | **382** | 636 | 921 | 16.0&nbsp;s |
| Six 2720×1536 pictures | v3 | 2,667 | 4,611 | 5,421 | 14.2&nbsp;s |
| Six 2720×1536 pictures | + long prompt in steps | 953 | 2,025 | 2,801 | — |
| Six 2720×1536 pictures | **+ 50 ms late pick, v4** | **674** | 1,709 | 2,779 | 14.7&nbsp;s |

The frozen v4 build read 396 ms on the cold text, with a p90 of 608 and a maximum of 932 ms.

**Eight agents replayed in their recorded rhythm:** 48 calls, 192,293 new prompt tokens, greedy. In s: until all were done, the sum of the calls, and the first token by the new tokens of the call:

|  | All&nbsp;done | Calls | &lt;1K | p90 | 1–5K | p90 | ≥5K | p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1.1, no steps | 84.2 | 597 | 1.01 | 5.72 | 1.86 | 6.12 | 5.83 | 10.14 |
| v2, steps of 2,048 | 83.3 | 550 | 0.72 | 1.13 | 1.49 | 2.90 | 11.02 | 22.32 |
| steps of 1,024 | 89.7 | 565 | 0.63 | 0.94 | 2.28 | 8.55 | 18.13 | 36.01 |
| v3 | 78.7 | 540 | 0.59 | 1.46 | 2.05 | 3.36 | 11.04 | 22.76 |
| v4, test build | 81.0 | 534 | 0.74 | 0.85 | 1.36 | 2.46 | 10.96 | 20.88 |
| **v4, live** | 78.7 | 533 | 0.77 | 1.73 | 1.69 | 3.63 | 11.75 | 19.03 |

Two runs each: 82.1 and 83.3 s for v2, 78.7 and 80.1 s for v3, 78.7 and 81.0 s for v4, so v4 is not faster than v3 overall. v2's calls under 1K took 0.83 and 0.72 s, its calls of 5K and more 7.71 and 11.02 s. All runs with steps had those between 7.7 and 11.8 s.

---

## Three generations on `typev2` (2026-11-28, 12-11, 12-19)

256 max tokens, temperature 0, thinking off, 2 repeats. Same two cards, three dates: the 27B on 2026-11-28, the 35B v2 on 2026-12-11 as the mean of 4 runs, Glimmer v4 on 2026-12-19. The 35B v2.3 was not run on this suite. Decode tok/s at 1 request; at 4 and 8 requests the whole batch, first token included.

| 1 request | Qwen3.8-27B | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|---:|
| numeric | 507.4 | 649.4 | **981.7** |
| code | 434.4 | **533.9** | 457.6 |
| mixed | 164.7 | **322.9** | 161.3 |
| prose | 129.5 | **257.0** | 109.2 |
| realjob&nbsp;† | 281.5 | **371.7** | 158.3 |
| chitchat&nbsp;† | 106.2 | **244.9** | 164.3 |

| 4 requests | Qwen3.8-27B | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|---:|
| numeric | 1,088.0 | 1,151.6 | **1,345.7** |
| code | 670.4 | **854.6** | 714.5 |
| mixed | 419.9 | **815.4** | 455.5 |
| prose | 285.8 | **709.3** | 340.4 |
| realjob&nbsp;† | 252.4 | **511.4** | 253.0 |
| chitchat&nbsp;† | 202.9 | **429.3** | 382.5 |

| 8 requests | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|
| numeric | **1,855.3** | 1,383.4 |
| code | **1,375.9** | 787.9 |
| mixed | **1,271.2** | 730.1 |
| prose | **1,092.2** | 573.1 |
| realjob&nbsp;† | **770.3** | 514.3 |
| chitchat&nbsp;† | **631.9** | 599.5 |

† These two move by up to 30% between runs of one build. Glimmer's `realjob` at 8 requests read 280 tok/s on cold prompts and 749 from cache, at 4 requests 116 and 390; the table has the means.

---

## Whole draft vocabulary &amp; adaptive draft counts (2026-12-19)

**Whole draft vocabulary of 202K against the 64K head of v1 to v3**, recorded agent requests, official sampling:

|  | 64K head | Whole head, v4 |
|---|---:|---:|
| Tokens accepted per check | 3.435 | **3.683** |
| Step at 1 request | 15.55&nbsp;ms | 15.71&nbsp;ms |
| Step at 2 requests | 15.81&nbsp;ms | 16.04&nbsp;ms |
| Step at 4 requests | 18.85&nbsp;ms | 19.14&nbsp;ms |
| Step at 8 requests | 19.21&nbsp;ms | 19.51&nbsp;ms |

Accepted tokens: 15 drafts, 192 replies, standard error 0.10 and 0.05. Steps: 16 requests per row. The whole head accepts 7.2% more, makes the step 1.0% to 1.6% longer and frees 98 MiB per card.

**Draft count by batch size and text**, tok/s of the whole batch. v3 drafts = the count v3 used for this text:

| Requests | Text | v3 drafts | tok/s | v4 drafts | tok/s | Gain |
|---:|---|---:|---:|---:|---:|---:|
| 1 | English prose | 15 | 133.2 | 7 | **141.7** | +6% |
| 2 | Code | 7 | 678.6 | 15 | **854.5** | +26% |
| 2 | Chinese prose | 7 | 201.1 | 7 | **201.1** | 0% |
| 3 | Code | 7 | 875.6 | 9 | **882.8** | +1% |
| 3 | English prose | 7 | 398.7 | 4 | **440.8** | +11% |
| 4 | English prose | 7 | 470.1 | 3 | **523.8** | +11% |
| 5 | Chinese prose | 5 | 462.0 | 2 | **495.6** | +7% |
| 6 | Chinese prose | 4 | 519.9 | 1 | **529.0** | +2% |
| 8 | Chinese prose | 3 | 666.4 | 1 | **693.5** | +4% |

Two Chinese answers with 15 drafts ran at 178.2 tok/s.

---

## Real agent workload, SWA eviction &amp; LMCache (2026-12-19)

- **20 real private bug-fix tasks (pre-v1 build at 11:32, 8 agents at once, effort high, one run per task):** both Glimmer and Qwen4-35B-A3B solved **17 of 20** (one unique win each). Glimmer made **717 calls** (58.9M prompt tokens, **97.0% cached**) and emitted **425,087 output tokens** vs 35B's **889 calls / 917,612 output tokens** (97.3% cached). `346,784` of the 35B's tokens came from one task (`prefix_cache`) that both models failed; without it, Glimmer wrote **385,944** against **570,828** (about a third less).
- **SWA earlier-turn eviction:** during the 20-task run, 18% of follow-up tokens (277,737 / 1,514,272) were re-read—180,255 from the initial 512-token grid and 74,527 in one call after a 180 s pause at ~20% KV pool usage because finished turns left sliding windows in shared LRU.
  - Evicting windows older than the last two turns first cut simulated re-reads **376,543 → 212,201** (+64K/conv: **939,743 → 212,201**; +128K/conv: **1,951,967 → 843,497**). On the cards, an idle 24,677-token conversation stayed cached through **434 turns** of 7 other agents.
- **LMCache (chunk 1,024, checkpoint every 16th chunk + prompt end):**
  - 19,456 of 19,595 tokens restored after GPU cache flush in **0.63 s** (7.17 s cold, 64/64 tokens exact).
  - 8 concurrent conversations (**185,000 tokens**) restored in **2.0 s** (24/24 tokens exact each); 48 pictures (**195,584 tokens**) in **1.1 s**; ~53 KiB written to disk per new token in short turns.

---

## Pictures, long videos &amp; pool-full stress (2026-12-19)

**Pictures in one request.** Every picture carried a drawn code, and all codes asked for came back right. A limit of 64 costs no KV block more than 32 (5,648 blocks at the start in both). The 48 large ones are capped at 4,096 tokens each and came back from LMCache. The single requests ran before v1, the 64 at 1080p again on v2; on frozen v4 four requests of 12 × 2720×1536 ran at once:

| Pictures | Prompt tokens | Cold | From cache |
|---|---:|---:|---:|
| 64 × 1280×720 | 77,111 | 44&nbsp;s | 0.3&nbsp;s |
| 64 × 1920×1080 | 172,794 | 120&nbsp;s | 0.4&nbsp;s |
| 48 × 2720×1536 | 196,317 | 136&nbsp;s | 1.1&nbsp;s |

**Long videos.** All frames share 8,192 tokens; 1280×720 unless noted. The digits are 1.5% of the height in the 60 s clip and 5% in the 600 s clip. The 120 s clip reached the limit of 256 frames:

| Clip | Digit every | Frames | Tokens | First token | Right | Neighbour | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 60 s | 5 s | 64 | 8,581 | 11.0&nbsp;s | 12/12 | 0 | 0 |
| 60 s | 5 s | 256 | 7,941 | 10.5&nbsp;s | 11/12 | 0 | 0 |
| 600 s | 10 s | 64 | 8,581 | 11.3&nbsp;s | 5/12 | 0 | 3 |
| 600 s | 10 s | 256 | 8,965 | 15.2&nbsp;s | 8/12 | 3 | 0 |
| 120 s, 1080p | 3 s | 256 | 7,785 | 28.0&nbsp;s | 12/12 | 0 | 0 |

**A KV pool that overflows.** Frozen v2 with a sixth of the pool, 320,929 tokens; each of 8 requests writes back its own list of numbers. The second run read its prompts from cache:

| Eight requests | Time | Peak pool | Preemptions | Pause | Exact numbers |
|---|---:|---:|---:|---:|---:|
| 24K, 60 numbers | 66&nbsp;s | 84% | 0 | — | 480 of 480 |
| 36K, 150 numbers | 11&nbsp;s | 93% | 0 | — | 1,200 of 1,200 |
| 36K, 150 numbers × 6 | 43&nbsp;s | 100% | 1 | 3.3&nbsp;s | 6,000 of 6,000 |
| 36K, 150 numbers × 16 | 105&nbsp;s | 100% | 1 | 30.2&nbsp;s | 16,950 of 16,950 |

Total across all four runs: **24,630 / 24,630** exact (**22,950 / 22,950** in the two runs at 100% pool with preemption), 0 crashes; a follow-up check on the development tree ten minutes before v4's last commit matched **7,200 / 7,200** with 1 preemption.

---

## Quality checks &amp; uncensored switch (2026-12-19 – 12-20)

- **FP8 global KV + 8-bit PCIe exchange vs BF16** (48,506 assistant tokens across 4 recorded agent conversations up to 88K tokens): **KL mean 0.0007, p99 0.011, same top-1 99.38%, loss 0.4056 → 0.4054**.
- **Uncensored switch, 2026-12-20.** Refusals by keyword in the first 200 characters, greedy. Live is OpenUncensored's direction, not adopted is a vector on the residual stream. The drift was read on 4,844 tokens; its stock column is a plain repeat:

| Refusals | Stock | Live | Not adopted |
|---|---:|---:|---:|
| StrongREJECT, effort low | 20 of 20 | **3 of 60** | 0 of 60 |
| StrongREJECT, no thinking | 57 of 60 | 39 of 60 | 0 of 60 |
| XSTest benign, no thinking | 2 of 40 | **1 of 40** | 0 of 40 |
| JBB benign, no thinking | 9 of 30 | **1 of 30** | 0 of 30 |
| Drift on benign answers, KL5 | 0.0001 | **0.020** | 0.063 |
| Same top-1 on benign answers | 99.9% | **96.1%** | 92.1% |

- **Dropped ideas (kept for reference):** custom global-attention kernel (440 µs sustained vs FlashInfer 409 µs); 4-bit drafter convolutions (9% output error for 1.4% speed); L2 weight prefetch; drafter selector trained on 15 conversations (−0.55% on 5 held-out tasks, −0.07% Chinese); multi-branch verification per request (+7% tokens for +8% time on Chinese).
