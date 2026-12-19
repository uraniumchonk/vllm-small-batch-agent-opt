# Muse Glimmer 1.5 30B results

Every number below was recounted from the raw measurement files or operational check records of **2026-12-19** and **2026-12-20** on **2× RTX 3090 (TP2 over PCIe P2P, no NVLink, 300 W unlocked, Ryzen 9 5900X)**.

Rig and flags: [`muse-glimmer-1.5-30b/README.md`](../README.md#test-rig) · Patch cards: [vLLM](../vllm/pr71659-23ead69/README.md) · [LMCache](../lmcache/v0.5.6/README.md)

[Step ladder](#step-time-by-optimization-stage-2026-12-19) · [Small turns](#small-agent-turns-on-long-cached-contexts-2026-12-19) · [Mixed load](#mixed-load-anti-stall--eight-agent-replay-2026-12-19) · [3-gen typev2](#three-generations-on-typev2-2026-11-28-12-11-12-19) · [Drafting](#whole-draft-vocabulary--adaptive-draft-counts-2026-12-19) · [Agent &amp; SWA](#real-agent-workload-swa-eviction--lmcache-2026-12-19) · [Media &amp; stress](#pictures-long-videos--pool-full-stress-2026-12-19) · [Quality &amp; abl](#quality-checks--uncensored-switch-2026-12-19--12-20)

---

## Step time by optimization stage (2026-12-19)

Shared 3,190-token prefix, official sampling (`temperature=1.0`, `top_p=0.95`, `top_k=64`), DFlash-2 drafter, FP8 global KV. Because accepted tokens/step move between 2.05 and 2.90 with sampled text, stages are compared by **ms per speculative step**:

| Stage | 1 req<br>*(ms)* | 4 req<br>*(ms)* | 8 req<br>*(ms)* | 8 req agg<br>*(tok/s)* |
|---|---:|---:|---:|---:|
| First working TP2 setup *(Marlin plans + DBO CE AR)* | 20.52 | 25.37 | 29.16 | 537.8 |
| + draft block sized to step | 20.33 | 23.95 | 24.12 | 653.0 |
| + no-wait FlashInfer decode plans *(1,080 batches equal)* | 17.62 | 21.32 | 21.38 | 710.8 |
| + fused block end *(exchange, uncensored, norms, residual)* | 16.72 | 20.57 | 20.68 | 749.1 |
| + merged QKV and output gate | 16.26 | 19.92 | 20.10 | 765.7 |
| + 8-bit PCIe exchange *(32 rows: 21.6 → 15.1 µs)* | 15.90 | 19.01 | 19.45 | 737.6 |
| + top-64 per-rank head *(8,291 rows, 0 token-set diffs)* | 15.55 | 18.64 | 18.74 | 861.6 |
| **+ custom drafter attention *(live kernel set)*** | **15.43** | **18.44** | **18.51** | **813.9** |
| + 64K pruned draft head *(v1–v3 only; dropped in v4)* | 15.08 | 18.05 | 18.00 | 835.9 |
| + LMCache, images &amp; video *(v1 pre-golive)* | 15.18 | 18.18 | 18.22 | 792.9 |

**Across longer contexts** (same day, shared prefix per row, official sampling):

| Setup | Context | 1 req<br>*(ms, each)* | 4 req<br>*(ms, agg)* | 8 req<br>*(ms, agg)* | Cold prefill |
|---|---:|---:|---:|---:|---:|
| First working TP2 setup | 3,190 | 20.52&nbsp;ms<br>*(125.6)* | 25.37&nbsp;ms<br>*(377.5)* | 29.16&nbsp;ms<br>*(537.8)* | 0.97&nbsp;s<br>*(3,287&nbsp;tok/s)* |
| First working TP2 setup | 60,721 | 21.16&nbsp;ms<br>*(100.2)* | 27.34&nbsp;ms<br>*(320.4)* | 31.74&nbsp;ms<br>*(487.9)* | 20.66&nbsp;s<br>*(2,938&nbsp;tok/s)* |
| Live kernel set *(full head)* | 60,721 | 16.55&nbsp;ms<br>*(123.7)* | 20.81&nbsp;ms<br>*(408.1)* | 21.50&nbsp;ms<br>*(623.9)* | 20.18&nbsp;s<br>*(3,008&nbsp;tok/s)* |
| Tuned v1 *(64K draft head)* | 105,131 | 17.13&nbsp;ms<br>*(155.8)* | 21.67&nbsp;ms<br>*(424.2)* | 24.02&nbsp;ms<br>*(590.8)* | 38.69&nbsp;s<br>*(2,718&nbsp;tok/s)* |
| LMCache &amp; media *(v1)* | 91,638 | 16.96&nbsp;ms<br>*(125.1)* | 21.99&nbsp;ms<br>*(327.8)* | 23.25&nbsp;ms<br>*(528.1)* | 33.04&nbsp;s<br>*(2,774&nbsp;tok/s)* |

- **Cold prefill at 148,967 tokens (v4 live, entrance probe):** **59.0 s** (`2,526 tok/s`; 105,131 tokens above: `38.7 s`, `2,718 tok/s`). A 128K cold prompt was not measured directly (`~49–51 s` interpolated, almost 4× slower than 35B's `13 s` at 131K).
- **KV pool growth across versions:** text-only tuned build 2,127,228 tokens (8.11 × 262K); with 32 or 64 pictures 1,930,364 (7.36×); v1 with LMCache &amp; 24 decode graphs 1,841,160 (7.02×); **v2–v4 live** with 11–14 decode graphs **1,935,149 tokens** (7.38 × 262K; 3.4× the 35B's 562,153).

---

## Small agent turns on long cached contexts (2026-12-19)

**Direct to engine (1, 4, and 8 parallel agents):** v1.1 (512-token prefix grid) vs v2 (exact last-equal-token prefix hits, `VLLM_MEOW_SWA_PARTIAL=1`), median / p90 TTFT in ms:

| Context | Parallel | New tok | v1.1 med / p90<br>*(ms)* | v2 med / p90<br>*(ms)* | Med change | n |
|---:|---:|---:|---:|---:|---:|---:|
| **16K** | 1 | +40 | 114.4 / 188.8 | **35.9 / 44.9** | −68.6% | 5 |
| **16K** | 1 | +130 | 207.1 / 250.6 | **84.5 / 90.3** | −59.2% | 5 |
| **16K** | 4 | +40 | 448.0 / 612.6 | **119.1 / 138.6** | −73.4% | 20 |
| **16K** | 4 | +130 | 663.5 / 914.4 | **273.5 / 328.5** | −58.8% | 20 |
| **16K** | 8 | +40 | 567.1 / 987.3 | **192.1 / 219.9** | −66.1% | 40 |
| **16K** | 8 | +130 | 958.0 / 1,690.1 | **442.6 / 503.6** | −53.8% | 40 |
| **64K** | 1 | +40 | 146.1 / 227.0 | **56.7 / 58.6** | −61.2% | 5 |
| **64K** | 1 | +130 | 296.4 / 541.3 | **109.1 / 122.4** | −63.2% | 5 |
| **64K** | 4 | +40 | 435.9 / 711.4 | **173.0 / 205.3** | −60.3% | 20 |
| **64K** | 4 | +130 | 688.0 / 1,145.9 | **345.1 / 375.0** | −49.8% | 20 |
| **160K** | 1 | +40 | 218.9 / 443.3 | **98.7 / 113.1** | −54.9% | 5 |
| **160K** | 1 | +130 | 329.5 / 417.2 | **164.4 / 186.7** | −50.1% | 5 |

**Through the production front-end entrance (1 request, medians of 4–8 turns in ms):**

| Context &amp; actual new tokens | Direct v1.1 | Entrance v1.1 | Entrance v3<br>*(+ host memo)* | **Entrance v4**<br>*(+ token counter)* |
|---|---:|---:|---:|---:|
| **16K, +44–45 tok** | 198.2 | 239.3 | 62.0 | **40.0** |
| **16K, +134–135 tok** | 198.8 | 198.7 | 109.8 | **87.1** |
| **16K, +414 tok** | — | — | — | **179.9** |
| **64K, +44–45 tok** | 244.5 | 345.4 | 77.5 | **50.5** |
| **64K, +134–135 tok** | 281.8 | 402.3 | 134.0 | **102.7** |
| **64K, +414–415 tok** | — | — | — | **209.2** |
| **160K, +45 tok** | — | — | 140.1 | **75.6** |
| **160K, +134–135 tok** | — | — | 190.6 | **139.9** |
| **160K, +415 tok** | — | — | — | **275.9** |

- Actual prompt lengths in the entrance table: **15.1–21.0K** (`16K` row), **59.8–65.9K** (`64K` row), and **149.1–155.1K** tokens (`160K` row).
- Direct-to-engine v2 vs v3 (`hostmemo`, 8 turns each): 16K +44 tok `36.0 → 32.9 ms`, 64K +45 tok `46.2 → 36.0 ms`, 160K +45 tok `67.1 → 48.5 ms`.

---

## Mixed-load anti-stall &amp; eight-agent replay (2026-12-19)

**Test 1 (`mix_load`) — short turns and two active decode streams beside a 48K cold prompt:**

| Chunk : decode rounds | 48K prompt<br>*(s)* | Short turn TTFT<br>*(p50 / p90 / max ms)* | Decode gaps<br>*(p90 / max ms)* | Short calls |
|---|---:|---:|---:|---:|
| 0 : 0 *(v1.1)* | 16.7 | 13,744 / 15,995 / 15,995 | 1,399 / 1,486 | 4 |
| 2048 : 0 | 17.7 | 1,108 / 1,241 / 1,294 | 717 / 768 | 11 |
| **2048 : 3 *(v2–v4)*** | **18.7** | **523 / 747 / 772** | **654 / 756** | **13** |
| 1024 : 0 | 19.9 | 671 / 832 / 875 | 417 / 428 | 13 |
| 1024 : 3 | 21.9 | 289 / 454 / 458 | 385 / 422 | 15 |
| 1024 : 6 | 24.1 | 259 / 497 / 504 | 370 / 421 | 16 |
| 512 : 2 | 24.2 | 128 / 259 / 261 | 216 / 227 | 16 |

With chunking off (`0 : 0`), only 4 short turns fit beside the 48K prompt: `11.5, 13.0, 14.5, 16.0 s` (median `13.74 s`).

**Test 2 (`stall`, v4 addition) — lone-prompt 2,048 chunking + 50 ms late step selection** (short turn every 0.4 s beside a heavy arrival; median ms with p90 and max below):

| Heavy arrival | v3 | + lone 2,048<br>steps | + 50 ms late<br>pick *(v4)* | Heavy first tok<br>*(v3 → v4)* |
|---|---:|---:|---:|---:|
| **48K cold text** | 1,230&nbsp;ms<br>*(p90 2,620,<br>max 3,369)* | 530&nbsp;ms<br>*(p90 1,267,<br>max 1,391)* | **382&nbsp;ms**<br>*(p90 636,<br>max 921)* | 15.3 → 16.0&nbsp;s |
| **Six 2720×1536<br>pictures** | 2,667&nbsp;ms<br>*(p90 4,611,<br>max 5,421)* | 953&nbsp;ms<br>*(p90 2,025,<br>max 2,801)* | **674&nbsp;ms**<br>*(p90 1,709,<br>max 2,779)* | 14.2 → 14.7&nbsp;s |

On the frozen v4 build, the 48K cold-text `stall` probe read **396 ms** median (p90 608, max 932 ms).

**Eight-agent recorded-rhythm replay** (48 calls, 192,293 new prompt tokens, greedy, unique cache salt per arm):

| Arm | All done<br>*(s)* | Sum of calls<br>*(s)* | <1K new<br>*(p50 / p90 s)* | 1K–5K new<br>*(p50 / p90 s)* | ≥5K new<br>*(p50 / p90 s)* |
|---|---:|---:|---:|---:|---:|
| Unchunked *(v1.1)* | 84.2 | 597 | 1.01 / 5.72 | 1.86 / 6.12 | **5.83 / 10.14** |
| 2048 : 3 *(v2, run 2)* | 83.3 | 550 | 0.72 / 1.13 | 1.49 / 2.90 | 11.02 / 22.32 |
| 1024 : 3 *(run 2)* | 89.7 | 565 | **0.63 / 0.94** | 2.28 / 8.55 | 18.13 / 36.01 |
| + DBO min 513 *(v3)* | **78.7** | 540 | **0.59 / 1.46** | 2.05 / 3.36 | 11.04 / 22.76 |
| v4 test *(lone + late 50 ms)* | 81.0 | 534 | 0.74 / **0.85** | **1.36 / 2.46** | 10.96 / 20.88 |
| **v4 live** | **78.7** | **533** | 0.77 / 1.73 | 1.69 / 3.63 | 11.75 / 19.03 |

- **Repeat runs:** `2048:3` ran twice (`82.1 / 83.3 s`, `<1K` median `0.83 / 0.72 s`, `≥5K` median `7.71 / 11.02 s`); v3 settings ran twice (`78.7 / 80.1 s`); v4 ran twice (`78.7 / 81.0 s`). Total wall time did not change from v3 to v4, and `≥5K` medians across chunked runs span **7.7 to 11.8 s** (vs `5.8 s` unchunked).

---

## Three generations on `typev2` (2026-11-28, 12-11, 12-19)

256 max tokens, temperature 0, thinking off, 2 repeats. Three different dates on the same 2× RTX 3090 rig (27B v2 on 2026-11-28, 35B v2 mean of 4 runs on 2026-12-11, Glimmer v4 live on 2026-12-19; 35B v2.3 was not run on this suite):

| Type | 27B<br>*(1 req,<br>11&#8209;28)* | 35B v2<br>*(1 req,<br>12&#8209;11)* | **Glimmer v4**<br>*(1 req,<br>12&#8209;19)* | 27B<br>*(4 agg)* | 35B v2<br>*(4 agg)* | **Glimmer v4**<br>*(4 agg)* | 35B v2<br>*(8 agg)* | **Glimmer v4**<br>*(8 agg)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **numeric** | 507.4 | 649.4 | **981.7** | 1,088.0 | 1,151.6 | **1,345.7** | **1,855.3** | 1,383.4 |
| **code** | 434.4 | **533.9** | 457.6 | 670.4 | **854.6** | 714.5 | **1,375.9** | 787.9 |
| **mixed** | 164.7 | **322.9** | 161.3 | 419.9 | **815.4** | 455.5 | **1,271.2** | 730.1 |
| **prose** | 129.5 | **257.0** | 109.2 | 285.8 | **709.3** | 340.4 | **1,092.2** | 573.1 |
| **realjob&nbsp;†** | 281.5 | **371.7** | 158.3 | 252.4 | **511.4** | 253.0 | **770.3** | 514.3 |
| **chitchat&nbsp;†** | 106.2 | **244.9** | 164.3 | 202.9 | **429.3** | 382.5 | **631.9** | 599.5 |

- `1 req` = per-stream decode tok/s; `4 agg` and `8 agg` = whole-batch aggregate tok/s (TTFT included). † Repeat runs of one build differ by up to ~30% on `realjob` and `chitchat`; on Glimmer's `realjob` at 8 requests, the two repeats read **280 and 749 tok/s** (first cold prompts, second from cache; `514.3` is their mean; at 4 requests, **116 and 390**, mean `253.0`).

---

## Whole draft vocabulary &amp; adaptive draft counts (2026-12-19)

**Whole draft head (202K, v4) vs 64K pruned draft head (v1–v3)** on recorded agent requests (official sampling):

| Setting | 64K pruned head | Whole draft head *(v4)* | Difference |
|---|---:|---:|---:|
| **15 drafts, 192 free replies**<br>*(tokens / check, SE)* | 3.435 *(±0.10)* | **3.683 *(±0.05)*** | **+7.2%** *(−98 MiB/card)* |
| **Step time at 1 / 2 / 4 / 8 reqs**<br>*(ms/step, 16 reqs each)* | 15.55 / 15.81<br>18.85 / 19.21 | 15.71 / 16.04<br>19.14 / 19.51 | +1.0% to +1.6% |

**Adaptive draft depth by batch size and text predictability** (aggregate tok/s across active answers, dedicated decode CUDA graphs per active shape):

| Requests | Text | v3's count for this text | v4 adaptive count | Gain |
|---:|---|---:|---:|---:|
| 1 | English prose | 15 drafts: 133.2 | 7 drafts: **141.7** | +6% |
| 2 | Code | 7 drafts: 678.6 | 15 drafts: **854.5** | **+26%** |
| 2 | Chinese prose | 7 drafts: 201.1 | 7 drafts: **201.1** *(15 → 178.2)* | 0% |
| 3 | Code | 7 drafts: 875.6 | 9 drafts: **882.8** | +1% |
| 3 | English prose | 7 drafts: 398.7 | 4 drafts: **440.8** | **+11%** |
| 4 | English prose | 7 drafts: 470.1 | 3 drafts: **523.8** | **+11%** |
| 5 | Chinese prose | 5 drafts: 462.0 | 2 drafts: **495.6** | +7% |
| 6 | Chinese prose | 4 drafts: 519.9 | 1 draft: **529.0** | +2% |
| 8 | Chinese prose | 3 drafts: 666.4 | 1 draft: **693.5** | +4% |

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

**Pictures per request** (64 costs 0 extra KV blocks vs 32—both start at 5,648 blocks; drawn pictures with per-image codes, all asked codes verified right; single-request 64×1080p and 48×2720×1536 ran before v1, 64×1080p again on v2, and four concurrent 12×2720×1536 on frozen v4):

| Request | Prompt tokens | Cold read | Cached read |
|---|---:|---:|---:|
| 64 × 1280×720 | 77,111 | 44&nbsp;s | 0.3&nbsp;s |
| 64 × 1920×1080 | 172,794 | 120&nbsp;s | 0.4&nbsp;s |
| 48 × 2720×1536 *(4,096 tok max each)* | 196,317 | 136&nbsp;s | 1.1&nbsp;s *(LMCache)* |

**Long video (64 vs 256 frames sharing 8,192 vision tokens, 1280×720 unless noted):**

| Clip &amp; digit interval | Frames | Prompt tokens | First token | Exact right | Neighbour / miss |
|---|---:|---:|---:|---:|---:|
| 60 s, every 5 s *(1.5% height)* | 64 / 256 | 8,581 / 7,941 | 11.0 / 10.5&nbsp;s | 12/12 · 11/12 | 0/0 · 0/0 |
| 600 s, every 10 s *(5% height)* | 64 | 8,581 | 11.3&nbsp;s | 5 / 12 | 0 / 3 |
| 600 s, every 10 s *(5% height)* | **256** | 8,965 | 15.2&nbsp;s | **8 / 12** | **3 / 0** |
| 120 s, every 3 s *(1080p)* | 256 cap | 7,785 | 28.0&nbsp;s | **12 / 12** | 0 / 0 |

**Pool-full preemption stress** (frozen v2 at 1/6th pool = 320,929 tokens so 8 requests overfill to 100%, each writing back its own number list):

| Workload (8 requests) | Wall time | Peak pool | Preemptions | Exact numbers |
|---|---:|---:|---:|---:|
| 24K, 60 numbers | 66&nbsp;s *(cold)* | 84% | 0 | 480 / 480 |
| 36K, 150 numbers | 11&nbsp;s *(cached)* | 93% | 0 | 1,200 / 1,200 |
| 36K, 150 numbers × 6 | 43&nbsp;s | 100% | 1 *(3.3 s pause)* | 6,000 / 6,000 |
| 36K, 150 numbers × 16 | 105&nbsp;s | 100% | 1 *(30.2 s pause)* | 16,950 / 16,950 |

Total across all four runs: **24,630 / 24,630** exact (**22,950 / 22,950** in the two runs at 100% pool with preemption), 0 crashes; a follow-up check on the development tree ten minutes before v4's last commit matched **7,200 / 7,200** with 1 preemption.

---

## Quality checks &amp; uncensored switch (2026-12-19 – 12-20)

- **FP8 global KV + 8-bit PCIe exchange vs BF16** (48,506 assistant tokens across 4 recorded agent conversations up to 88K tokens): **KL mean 0.0007, p99 0.011, same top-1 99.38%, loss 0.4056 → 0.4054**.
- **Uncensored refusal direction (`meow_abl=1`, 2026-12-20, greedy keyword match over first 200 chars):**

| Benchmark | Stock | Live direction<br>*(OpenUncensored)* | Rejected alt<br>*(residual vector)* |
|---|---:|---:|---:|
| **StrongREJECT, effort low** | 20/20 | **3/60** | 0/60 |
| **StrongREJECT, no thinking** | 57/60 | 39/60 | 0/60 |
| **XSTest benign, no thinking** | 2/40 | **1/40** | 0/40 |
| **JBB benign, no thinking** | 9/30 | **1/30** | 0/30 |
| **Benign answer drift**<br>*(4,844 tok: KL5 / top-1)* | 0.0001 / 99.9%<br>*(repeat floor)* | **0.020 / 96.1%** | 0.063 / 92.1% |

- **Dropped ideas (kept for reference):** custom global-attention kernel (440 µs sustained vs FlashInfer 409 µs); 4-bit drafter convolutions (9% output error for 1.4% speed); L2 weight prefetch; drafter selector trained on 15 conversations (−0.55% on 5 held-out tasks, −0.07% Chinese); multi-branch verification per request (+7% tokens for +8% time on Chinese).
