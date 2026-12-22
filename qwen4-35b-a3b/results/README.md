# Qwen4-35B-A3B results

Every number below was recounted from the raw result files of the run it names (sweep and bench JSON, Prometheus counters, engine and LMCache logs)—2026-12-05 for the initial tables, and 2026-12-11 for the v2 section (whole-stack tables from one 2026-12-11 window; lever rows from the 2026-12-10/11 windows named in the cards), 2026-12-12 for the v2.1 section (replay records of one session), and 2026-12-23 for the v2.4 to v2.6 section. Lines marked "from our records" were taken from the lab's written record and not recounted.

Rig and flags: [`qwen4-35b-a3b/README.md`](../README.md#test-rig) · Patch cards: [vLLM](../vllm/pr71659-23ead69/README.md) · [LMCache](../lmcache/v0.5.6/README.md)

[v2.4 to v2.6](#agents-beside-batch-work-v24-to-v26-2026-12-22) · [v2 vs v1](#v2-against-v1-2026-12-11-one-window) · [Baselines](#speed-against-the-baselines-2026-12-05-one-window-one-run-per-level) · [Step ladder](#step-time-at-one-request-by-stage) · [typev2](#per-prompt-type-typev2-against-the-qwen38-27b-2026-12-05) · [PLE FP8/BF16](#ple-table-fp8-vs-the-official-bf16-table-warm-and-cold-page-cache-2026-12-05) · [MoE noise](#run-to-run-noise-on-this-moe-model) · [NVMe/RAM](#ple-table-on-nvme-vs-in-ram-2026-12-05-two-runs-per-arm) · [Turns](#agent-turns-a-short-turn-on-a-long-cached-history-2026-12-05) · [Experiments](#experiments)

Conventions on this page:

- **Aggregate tok/s at 1/2/4/8:** sweep over the six bench prompts of the third-party repo named below (512 generated tokens each, temperature 0, thinking off). Level `n` runs `ceil(6/n)` rounds covering all six prompts. One run per level unless stated.
- **Step at 1 request:** `1000 × (1 + accepted draft tokens per step) / per-stream decode tok/s`, from the 1-request level of the sweep (decode only; time to first token excluded).
- **Repeat spread:** same-config repeats in one window differ by up to about ±5% per level; smaller differences are not treated as separated.
- **Rig & unpublished code:** all runs are on one machine, one pair of RTX 3090 on PCIe (no NVLink), vLLM PR #71659 tree. Measured trees also held E059 (published 2026-12-06 as patch 27) and unpublished E079 research code (direction files with multiple candidate sets, activation capture, norm-preserving and rank-k rows); neither was switched on in the runs up to 2026-12-12. The runs of 2026-12-22 had the direction file of E059 loaded, as production has, and no request used it.

---

## Agents beside batch work, v2.4 to v2.6 (2026-12-22)

Everything in this section went straight to the engine on the two RTX 3090, with other work on the machine's processor, unless a line says otherwise. The versions are v2.4 (12-22 14:49), v2.5 (12-22 17:55) and v2.6 (since 12-23 07:02).

![Qwen4-35B-A3B: median first token of an agent's next turn beside seven batch conversations, 940 ms on v2.5, 665 ms on v2.6 with the card tier off, 359 ms on v2.6](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_agent_beside_batch_v25_v26_20261222.svg)

### The agent's next turn beside seven batch conversations

|  | v2.5 | v2.6, card tier off | v2.6 |
|---|---:|---:|---:|
| First token, median | 940&nbsp;ms | 665&nbsp;ms | **359&nbsp;ms** |
| First token, 9 in 10 under | 1,175&nbsp;ms | 757&nbsp;ms | **625&nbsp;ms** |
| First token, worst | 1,524&nbsp;ms | **940&nbsp;ms** | 1,122&nbsp;ms |
| Turns still on the cards, of 22 | 1 | 0 | **19** |
| Chunks read back from memory | 2,954 | 5,748 | **744** |
| Chunks read back from disk | 2,506 | 0 | 0 |
| Batch work, tok/s | **466** | 465 | 444 |
| Batch answers begun | 182 | **184** | 174 |
| Batch first token, median | 1.4&nbsp;s | 1.4&nbsp;s | 2.3&nbsp;s |
| Batch first token, worst | **12.5&nbsp;s** | 18.7&nbsp;s | 13.6&nbsp;s |

- **Agent:** priority 0 and tagged, 126,882 to 158,772 tokens, back 1 to 28 s after each answer, 22 turns that count.
- **Batch:** seven conversations, prompts of 45K to 130K tokens, answers of 300 to 700.
- **Both are made for the test:** text cut from documents, temperature 0, the length of each answer set beforehand. A chunk is 1,088 tokens.
- **Each version:** one run of 200 s, 23:22 to 23:46, the same sizes and pauses, LMCache with 24 GB of memory and an empty disk store of 120 GB. The test engine's KV pool was 527,200 tokens. No request failed.
- **The card tier** keeps an agent's conversation on the cards for 15 s after its answer. 19 of the 22 pauses were shorter. The other three turns had to be read back, and two of them were the slowest of v2.6, 761 and 1,122&nbsp;ms.
- **An earlier round** on a disk store of 30 GB that was not empty had 792&nbsp;ms on v2.5 and 659&nbsp;ms on v2.6 with the card tier off, beside less batch work: 282 and 96 tok/s ([why](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/blob/main/FIELD_NOTES.md#two-ways-to-get-the-opposite-answer-from-a-test)).

Beside longer batch answers (prompts of 60K to 165K tokens, answers of 600 to 2,000, the agent at 167K to 200K). v2.5 was not run on this load:

|  | v2.6, card tier off | v2.6 |
|---|---:|---:|
| Turns that count | 22 | 23 |
| First token, median | 733&nbsp;ms | **327&nbsp;ms** |
| First token, 9 in 10 under | 938&nbsp;ms | **673&nbsp;ms** |
| First token, worst | 1,664&nbsp;ms | **965&nbsp;ms** |
| Turns still on the cards | 0 | **19** |
| Batch work, tok/s | **621** | 592 |
| Batch first token, median | **5.0&nbsp;s** | 7.3&nbsp;s |

### While the agent writes (v2.5)

One engine, `VLLM_MEOW_ASIDE` off, on, on, off. The agent's answer has 900 tokens; tok/s:

| Batch answers | Run | Agent, off | Agent, on | Batch together, off | Batch together, on |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 322 | **404** | **385** | 22 |
| 1 | 2 | 322 | **399** | **311** | 22 |
| 3 | 1 | 226 | **375** | **775** | 25 |
| 3 | 2 | 234 | **408** | **739** | 30 |
| 6 | 1 | 159 | **369** | **993** | 50 |
| 6 | 2 | 163 | **374** | **1,005** | 46 |

While a batch prompt of 60,000 tokens is read:

|  | Off, run 1 | Off, run 2 | On, run 1 | On, run 2 |
|---|---:|---:|---:|---:|
| Agent's first token | 5.00&nbsp;s | 4.93&nbsp;s | **0.59&nbsp;s** | **0.59&nbsp;s** |
| Batch prompt read after | **6.3&nbsp;s** | **6.2&nbsp;s** | 8.1&nbsp;s | 8.3&nbsp;s |
| Longest pause in the agent's answer | **34&nbsp;ms** | **38&nbsp;ms** | 190&nbsp;ms | 207&nbsp;ms |

This was a build of v2.5 before `VLLM_MEOW_ROOM` was added. All places or all blocks taken by batch work, first token of a request that goes first:

| Case | Without the rule | With it |
|---|---:|---:|
| 8 of 8 places, small test engine | 10.1&nbsp;s | **0.37&nbsp;s** |
| All KV blocks, small test engine | 18.1&nbsp;s | **0.40&nbsp;s** |
| 8 of 8 places, two cards, v2.5 | not measured | 102&nbsp;ms |
| 8 of 8 places, two cards, v2.6 | not measured | 88&nbsp;ms |

One reading each. The small test engine has four layers of the model on one RTX 3090. The two-card readings were taken right after the versions went live.

### The next turn: v2.4 against v2.3

The same requests to the engine before (13:29) and after (14:50) the switch, medians:

|  | v2.3 | v2.4 |
|---|---:|---:|
| First token, 24 turns of real conversations | 403&nbsp;ms | **201&nbsp;ms** |
| The 14 turns with pictures | 397&nbsp;ms | **196&nbsp;ms** |
| The 10 turns with text only | 437&nbsp;ms | **235&nbsp;ms** |
| First token, 9 in 10 under | 1,733&nbsp;ms | **1,519&nbsp;ms** |
| Next turn after an answer, 16 turns | 189&nbsp;ms | **71&nbsp;ms** |
| Tokens computed for that next turn | 610 | **270** |

- 24 of 24 turns were faster, by 48% in the median. 8 conversations of 38K to 158K tokens, not published.
- A test engine of v2.4 at 13:21, a few minutes before the v2.3 reading, had 233 ms, 24 of 24 faster.
- The 16 turns after an answer are short and made for the test: prompts of 1.7K to 8.8K tokens, answers of 45 to 982. 15 of them were faster.

Writing alone, tok/s per request, median. Four rounds each: prompts of 1,200 tokens cut from documents, answers of 500, temperature 0. v2.3 and v2.4 were read on the live engine, v2.5 and v2.6 on test engines:

| Requests | v2.3 | v2.4 | v2.5 | v2.6 |
|---:|---:|---:|---:|---:|
| 1 | 330 | 371 | 338 | 367 |
| 2 | 311 | 303 | 311 | 355 |
| 4 | 216 | 244 | 244 | 256 |
| 8 | 162 | 170 | 176 | 175 |

An earlier build of v2.5 read 298, 291, 217 and 161 the same day, so these runs do not separate the versions.

Drafts per step, real conversations at once, tok/s together, median of three:

| Requests | 2 drafts | 3 drafts | Change |
|---:|---:|---:|---:|
| 3 | 625 | **733** | +17.2% |
| 4 | 863 | 866 | +0.4% |
| 5 | 765 | 753 | −1.6% |
| 6 | 918 | 893 | −2.7% |
| 7 | 894 | 918 | +2.7% |

v2.4 to v2.6 take 3 drafts at 3 and 4 requests.

### What the disk cache drops (v2.5)

A replay of 88,944 recorded requests, 2026-12-14 to 12-22, through the eviction rule. Simulated. Counted from 12-16 on: 2,670 turns of agents and 73,897 batch requests. A lost turn is one of an agent that reads 10,000 tokens or more again. The last two columns count all tokens read again:

| Rule | Lost turns | Agents, tokens | Batch, tokens |
|---|---:|---:|---:|
| One LRU list, stock LMCache | 33 | 2.31&nbsp;M | 0.50&nbsp;M |
| Every use counts, tail first | 24 | 1.68&nbsp;M | 0.48&nbsp;M |
| + 50 GB kept for agents | 20 | 1.47&nbsp;M | 0.48&nbsp;M |
| + 100 GB | 9 | 0.73&nbsp;M | 0.48&nbsp;M |
| + 125 GB | 7 | 0.54&nbsp;M | 0.48&nbsp;M |
| **+ 150 GB, since v2.5** | **7** | 0.52&nbsp;M | 0.48&nbsp;M |
| + 200 GB | 7 | 0.50&nbsp;M | 0.48&nbsp;M |

The memory tier (v2.6, 8 GB for 30 minutes), in a replay of 92,124 requests of the same days: the agents read 146 GB from the disk instead of 313, batch work 3,710 instead of 3,463 (from our records).

## v2.1 against v2 (2026-12-12, one session)

v2.1 (production 2026-12-12 06:18 to 10:20, then v2.2: v2.1 plus two engine-exit fixes, patches 47–48; from 2026-12-13 00:28 v2.3: v2.2 plus patch 49, E106h; neither timed) is v2 plus patches 44–46 ([cards](../vllm/pr71659-23ead69/README.md#cards-v21-patches-4446-in-production-since-2026-12-12)):

- **Patches:** the E106 guard completed, E106c (sm_86 QSA tile table), the E106 head fix (a fitted correction folded into the draft lm_head; our fitted file is not published).
- **Session:** both trees in one test session before the swap, with their production flags, KV pool 561,182 tokens; sampled replay of 81 of our agent requests (not published), at 1 request and then 4 at a time.
- **Change:** paired by request, 95% bootstrap interval over requests.

|  | v2 | v2.1 | Change | 95% interval |
|---|---:|---:|---:|---:|
| Decode tok/s at 1 request | 399.4 | **408.2** | +2.2% | −0.4 to +4.9 |
| Step at 1 request | 8.110&nbsp;ms | **8.068&nbsp;ms** | −0.5% | −0.8 to −0.2 |
| tok/s per stream at 4 requests | 217.5 | **225.8** | +3.8% | +1.6 to +6.1 |
| tok/s of the batch at 4 requests | 676.8 | **689.8** | +1.9% | one pass each |

- The 1-request tok/s interval includes zero. 0 errors in 81 requests in each of the four passes.
- One session, one pass per arm and level; the three patches were not timed one by one in the engine (cards).

## v2 against v1 (2026-12-11, one window)

- **v1** (production 2026-12-05 to 12-11, the previous build): 27 patches; MTP 3 greedy drafts at 1–2 requests and 2 from 3 up, local argmax.
- **v2** (production 2026-12-11 09:51 to 2026-12-12 06:18, then [v2.1](#v21-against-v2-2026-12-12-one-session)): 43 patches (switches in [model README](../README.md#production-environment-switches)); MTP 4 probabilistic drafts at 1–2 requests and 2 from 3 up, block verification.
- **First v2 run:** 2026-12-11 06:05–07:54, rolled back to v1 after broken replies. The cause was the prefix cache, not v2's decoding or sampling:
  - The cached recurrent state (GDN and PLE state pages) is laid out by the draft count (3 in v1, 4 in v2). LMCache's object key does not carry that layout, and both builds read one store, so each build restored state the other had written.
  - In a test window a build restoring the other build's cached state gave broken first replies; on its own cache, none in 40.
  - The store is now emptied at every switch between builds whose stored state differs; v2 went live again on an empty store.
- **Window:** 2026-12-11 06:15–06:45, both on the production model folder (Qwen's 2026-12-07 MTP weights), v1 first then v2, each a fresh engine with the same test LMCache server pair (emptied before each arm) and no unpublished code switched on. **One run per version.** Usual background load: 1-minute load about 8–18.

### Sampled replay of our own traffic

41 recorded agent requests at their own sampling settings (not published), 1 request at a time, no added load. This and `typev2` are the v2-vs-v1 comparison (`decode tok/s = (output tokens − 1 per request) / decode time`; `step = decode time / steps`):

|  | tok/s | Step | Accepted | Load at start |
|---|---:|---:|---:|---:|
| v1 | 339.7 | 8.56&nbsp;ms | 1.919 | 8.4 |
| **v2** | **387.9** | **8.24&nbsp;ms** | **2.211** | 18.6 |

### Temperature-0 sweep (six bench prompts)

Conventions above (the 2026-12-05 method). Aggregate tok/s at 1 to 8 requests; the last three columns at 1 request:

|  | 1 req | 2 req | 4 req | 8 req | Per stream | Accepted | Step |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 322.3 | 488.5 | 781.1 | 1,171.2 | 335.85 | 1.714 | 8.08&nbsp;ms |
| **v2** | **340.1** | 481.0 | **817.5** | 1,171.2 | **362.68** | 1.679 | **7.39&nbsp;ms** |

- **Caveat:** this sweep undersells v2—at temperature 0 its probabilistic drafts give back their acceptance gain (E105g card: temperature-0 requests lose ~10% vs greedy drafts on the same build; accepted/step at 2/4/8 req: `1.586 / 1.333 / 1.324` for v1, `1.628 / 1.269 / 1.202` for v2).
- **KV pool** on the production engine (start log, 262,144 max context): v1 `584,403` tokens, v2 `561,182` tokens.

### typev2 (v1 vs v2)

256 max tokens, temperature 0, mean of 2 repeats in one run. Aggregate tok/s at 1 / 4 / 8 streams:

| 1 stream | v1 | v2 | Change |
|---|---:|---:|---:|
| **numeric** | 443.8 | **572.4** | +29.0% |
| **code** | 353.2 | **411.5** | +16.5% |
| **prose** | 240.2 | 245.5 | +2.2% |
| **mixed** | 291.5 | 306.2 | +5.0% |
| **realjob** † | 234.1 | 239.9 | +2.5% |
| **chitchat** † | 130.2 | 118.8 | −8.8% |

| 4 streams | v1 | v2 | Change |
|---|---:|---:|---:|
| **numeric** | 1,090.5 | **1,171.8** | +7.4% |
| **code** | 800.2 | **863.9** | +8.0% |
| **prose** | 675.3 | 683.6 | +1.2% |
| **mixed** | 777.8 | 798.7 | +2.7% |
| **realjob** † | 481.1 | 504.2 | +4.8% |
| **chitchat** † | 389.5 | 343.0 | −11.9% |

| 8 streams | v1 | v2 | Change |
|---|---:|---:|---:|
| **numeric** | 1,702.7 | **1,869.5** | +9.8% |
| **code** | 1,309.1 | **1,398.3** | +6.8% |
| **prose** | 1,055.2 | 1,093.2 | +3.6% |
| **mixed** | 1,234.8 | 1,225.7 | −0.7% |
| **realjob** † | 748.9 | 706.6 | −5.6% |
| **chitchat** † | 633.0 | 568.3 | −10.2% |

**† Repeat spread:** in other windows the same build's `chitchat` and `realjob` cells moved by up to ~30% between repeat runs (`code` and `numeric` by under 3%), so one run does not separate the two versions on `chitchat` and `realjob`.

### Long prompts (v1 vs v2)

1 request, server-default sampling, output length forced; decode tok/s:

| Prompt tokens | Output | v1 | v2 | Change |
|---:|---:|---:|---:|---:|
| **16,374** | 1K | 300.0 | **332.0** | +10.7% |
| **16,374** | 4K | 319.7 | **387.1** | +21.1% |
| **16,374** | 8K | 333.0 | **371.8** | +11.6% |
| **65,526** | 1K | 317.3 | **384.5** | +21.2% |
| **65,526** | 4K | 355.2 | 347.2 | −2.3% |
| **65,526** | 8K | 360.4 | **425.3** | +18.0% |
| **131,062** | 1K | 331.3 | **377.3** | +13.9% |
| **131,062** | 4K | 353.7 | 361.6 | +2.2% |
| **131,062** | 8K | 379.4 | **419.0** | +10.5% |
| **253,885** | 1K | 349.7 | 355.1 | +1.5% |
| **253,885** | 4K | 352.3 | **395.7** | +12.3% |
| **253,885** | 8K | 348.0 | **429.0** | +23.3% |

- **Repeat spread:** single decode cells moved by up to ~20% between repeat runs in other windows—read the rows, not one cell.
- **Time to first token** (3 requests per prompt size; one run, no prefill claim—repeat runs elsewhere were within 2%):
  - `16K`: v1 `1.53–1.60 s`, v2 `1.59–1.76 s` · `64K`: `6.40–6.52` / `6.59–6.96 s` · `128K`: `13.19–13.34` / `13.56–13.88 s` · `254K`: `27.18–27.46` / `28.13–28.92 s` (v1 `9,245–10,680` prompt tok/s, v2 `8,778–10,329`).

### Under CPU load (v1 vs v2)

Same 41-request sampled replay with busy-loop processes on the 24 hardware threads next to the engine. tok/s, step, accepted drafts per step:

| Added load | v1 | v2 | Change | v1 step | v2 step | v1 accepted | v2 accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| **none** | 339.7 | **387.9** | **+14.2%** | 8.56&nbsp;ms | 8.24&nbsp;ms | 1.919 | 2.211 |
| **24 at nice 19** | 326.8 | **394.3** | **+20.6%** | 8.80&nbsp;ms | 8.47&nbsp;ms | 1.889 | 2.355 |
| **12 at nice 0** | 320.3 | **387.2** | **+20.9%** | 8.75&nbsp;ms | 8.47&nbsp;ms | 1.812 | 2.289 |
| **24 at nice 0** | 281.4 | **319.5** | **+13.5%** | 10.31&nbsp;ms | 10.32&nbsp;ms | 1.913 | 2.311 |

24 processes at `nice 19` or 12 at normal priority cost each version 2–3% in step time; 24 at normal priority cost 20% (v1) and 25% (v2), equalizing step time so v2's lead comes from accepted tokens per step alone.

### v2 levers, measured one at a time (2026-12-10 and 12-11)

Each row is an A/B in one window on the stack built up to that lever, 1 request, our sampled replay of 81 agent requests (not published); details and spreads in each card:

| Lever | Patch | Step | tok/s |
|---|---|---:|---:|
| 64K pruned draft head | E105c | −0.35&nbsp;ms | ~+4% |
| GDN verify kernel split over CTAs | E105f | 8.20 → 8.07&nbsp;ms | +1.4% |
| Probabilistic drafts cut to top-k and top-p | E105g | — | 344.5 → 360.1 |
| 4 drafts at 1 request | — | — | 360.1 → 371.2 |
| Exact-candidate target head | E105h | 8.65 → 8.41&nbsp;ms | 375.3 → 388.5 |
| MTP input projections replicated | E105i | −0.2&nbsp;ms | 381.6 → 390.9 |
| Draft top-K 32 per rank | E105g | −0.14&nbsp;ms | — |
| IPC all-gather | E105k | 8.21 → 8.19&nbsp;ms | — |
| All-reduce fused into combine and norm | E105n | −0.14&nbsp;ms | — |
| Fused MoE round 4, bit 32 | E100 | not timed | — |
| CoW guard | E106 | 8.18 → 8.13–8.19&nbsp;ms | — |

- Probabilistic drafts are two kernels; this is their first version, +4.5% tok/s with 9.6% more accepted per step. 4 drafts is a speculative-config setting: one run, 368.9 tok/s in a second window. The exact-candidate head gave +3.5%.
- Draft top-K 32 kept the paired acceptance ratio at 1.000. The all-gather lies inside the spread and takes the NCCL kernels per step from 7 to 0. The fused all-reduce read −0.14 and −0.12&nbsp;ms in two pairs, bit-identical.
- MoE round 4 was not timed alone in the engine; a microbenchmark gave about −2 to −3% of the MoE block at M ≤ 4.

---

## Speed against the baselines (2026-12-05, one window, one run per level)

| tok/s | 1 req | 2 req | 4 req | 8 req |
|---|---:|---:|---:|---:|
| **True baseline** | 125.13 | 222.25 | 387.09 | 630.67 |
| **Third-party README settings** | 173.14 | 293.13 | 523.65 | 779.44 |
| **Our vLLM set** | 267.48 | 450.94 | 722.92 | 1,124.23 |
| **Our full set** | **281.95** | **457.75** | **741.43** | **1,130.30** |

| At 1 request | Per stream | Accepted | Step | KV pool |
|---|---:|---:|---:|---:|
| **True baseline** | 126.21 | — | 7.92&nbsp;ms | 545,961 |
| **Third-party README settings** | 176.82 | 0.782 | 10.08&nbsp;ms | 397,280 |
| **Our vLLM set** | 284.86 | 1.134 | 7.49&nbsp;ms | 552,303 |
| **Our full set** | **290.16** | **1.174** | **7.49&nbsp;ms** | **597,328** |

The true baseline is the PR build without patches, MTP off, P2P off, upstream PLE read. Third party is the same build with MTP 1. Our sets run MTP 2: the vLLM set without LMCache, the full set with it, as in production on 12-05. The KV pool is in tokens.

- Aggregate tok/s at 1/2/4/8 requests; `--max-model-len 262144` in all four arms. Full set over true baseline: **2.25× / 2.06× / 1.92× / 1.79×**; over third-party settings: **1.63× / 1.56× / 1.42× / 1.45×**. The baseline's step is shorter because it drafts nothing (1 token/step); per request it is the slowest. "Third-party README settings" are from `github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090` for a no-NVLink pair, run on our machine.
- **KV pool & FP8 A/B:** 597,328 tokens with 262,144 max len, `--gpu-memory-utilization 0.92`, BF16 KV, MTP 2, LMCache attached, and `--max-num-batched-tokens 4352` (without LMCache and that flag: 552,303). In an earlier pre-merge A/B (2026-12-05, 2 runs each, means), FP8 KV grew the pool from 343,188 to 563,055 tokens but ran `248.3 / 409.6 / 681.1 / 977.1` vs `263.1 / 442.6 / 739.3 / 1,071.0` tok/s (−5.6 / −7.5 / −7.9 / −8.8%), so we run BF16 KV.

## Step time at one request, by stage

Each row is one arm of one window (2026-12-04 and 12-05); rows from different windows are not an A/B. MTP 1 rows draft 1 token, MTP 2 rows 2:

| Step in ms at 1 request | Run 1 | Run 2 |
|---|---:|---:|
| PR tree, MTP 1, all switches off, PLE table on the slower NVMe | 9.66 | — |
| + E058, E046, E047, E045, upstream NVFP4 MTP lm_head | 8.33 | — |
| MTP 2, + E066 async PLE read, PLE table on the faster NVMe | 9.02 | — |
| + E067 dense GEMM | 8.34 | — |
| + E070 fused MoE, E071 epilogues, E072 overlap | 7.66 | 7.68 |
| E074 fused MoE v2 + E080 | 7.61 | 7.59 |
| + E081 fused MoE v3 | 7.47 | 7.48 |
| **Merged set, without and with LMCache** | 7.49 | 7.49 |

E047 covers prefill steps of up to 256 tokens, E070 batches of up to 16 tokens and E074 of up to 32. The base of row 5 read 8.48 and 8.43 ms in the same window.

The first two rows measured only the first bench prompt (`code`) at 1 request; later rows cover all six. **Correction (2026-12-05):** our notes had 7.9 ms and 7.66 ms for rows 5 and 7; those divided by aggregate tok/s, which includes TTFT. On the aggregate basis rows 5, 7, and 8 read 7.89, 7.66, and 7.98 / 7.71 ms.

## Per prompt type (typev2), against the Qwen3.8-27B (2026-12-05)

The `typev2` suite ([method](../../skills/measurement/references/typev2-method.md)), 256 max tokens, 2 repeats, temperature 0. `n1` = decode tok/s of 1 stream; `n4` = aggregate tok/s of 4 streams; `*` = stream gave no content timing, so aggregate tok/s (TTFT included) stands in for `n1`:

| n1 | 27B set v2 | 35B baseline \* | 35B, DFlash2 \* | 35B full set |
|---|---:|---:|---:|---:|
| **numeric** | 507.4 | 124.7 | 602.1 | 329.1 |
| **code** | 434.4 | 124.1 | 281.1 | 334.5 |
| **realjob** | 281.6 | 103.8 | 203.7 | 291.7 |
| **mixed** | 164.7 | 123.5 | 258.1 | 299.6 |
| **prose** | 129.6 | 124.2 | 267.2 | 260.2 |
| **chitchat** | 106.2 | 114.2 | 224.5 | 238.1 |

| n4 | 27B set v2 | 35B baseline | 35B, DFlash2 | 35B full set |
|---|---:|---:|---:|---:|
| **numeric** | 1,088.1 | 396.9 | 1,634.8 | 929.1 |
| **code** | 670.4 | 393.9 | 780.2 | 774.7 |
| **realjob** | 252.4 | 264.0 | 453.8 | 501.7 |
| **mixed** | 419.9 | 393.8 | 661.7 | 787.6 |
| **prose** | 285.8 | 399.3 | 626.4 | 693.1 |
| **chitchat** | 202.8 | 344.2 | 524.0 | 473.3 |

The 27B ran DFlash2 K=7 on 11-28. On the 35B the baseline has MTP off, the DFlash2 K=7 column only E066 and E067, the full set is 12-05 with MTP 2.

- The 35B full set beats the 27B on `prose`, `mixed`, `chitchat`, and `realjob` at both levels, and trails on `numeric` and `code` at 1 stream (`code` stopped at 86–87 tokens via EOS).
- The DFlash2 column carries neither E070–E081 nor LMCache, and uses the public drafter (not calibrated on our traffic); not a like-for-like comparison with the full set.
- **Correction (2026-12-05):** the DFlash2 `chitchat` n1 cell first read 146.9 (average of one stream's decode and the other repeat's aggregate stand-in); `224.5*` is the aggregate for both repeats.
- `realjob` and `chitchat` use our own records (not reproducible outside our machine).

<a id="ple-table-fp8-vs-the-official-bf16-table-warm-and-cold-page-cache-2026-12-05"></a>

## PLE table: FP8 vs the official BF16 table (2026-12-05)

Same full set; only the PLE table file differs (FP8 20.48 GB, BF16 ~41 GB, both on the faster NVMe). Warm order: FP8, BF16, BF16, FP8; cold arms evicted both tables from the page cache right before running. Aggregate tok/s at 1 to 8 requests; the last two columns at 1 request:

| Arm | 1 req | 2 req | 4 req | 8 req | Per stream | Accepted |
|---|---:|---:|---:|---:|---:|---:|
| FP8, run 1 | 287.6 | 476.9 | 742.8 | 1,114.4 | 295.7 | 1.201 |
| BF16, run 1 | 283.2 | 462.8 | 732.8 | 1,094.0 | 290.9 | 1.194 |
| BF16, run 2 | 283.1 | 452.9 | 727.6 | 1,138.8 | 291.4 | 1.189 |
| FP8, run 2 | 284.8 | 485.3 | 738.6 | 1,148.7 | 292.3 | 1.180 |
| FP8, cold | 287.1 | 463.4 | 744.8 | 1,091.1 | 296.0 | 1.234 |
| BF16, cold | 285.2 | 467.3 | 727.0 | 1,128.4 | 293.2 | 1.216 |

Quality: teacher-forced top-5 logprobs on frozen token IDs (885 tokens of bench passages, 7,300 tokens of 48 chat replies), each table on two separate server starts with E069's `DET_ALIGN` on. KL(top-5) against the first FP8 start, so the first row is the rerun floor:

| Arm | Bench KL | Bench top-1 | Chat KL | Chat top-1 | Bench NLL | Chat NLL |
|---|---:|---:|---:|---:|---:|---:|
| FP8, second start | 0.00662 | 0.9661 | 0.02596 | 0.9562 | 0.9756 | 0.1949 |
| BF16, first start | 0.00783 | 0.9650 | 0.02717 | 0.9527 | 0.9764 | 0.2015 |
| BF16, second start | 0.00851 | 0.9638 | 0.02660 | 0.9552 | 0.9867 | 0.1992 |

FP8 first start: bench NLL `0.9803`, chat NLL `0.1965`. BF16 second start vs BF16 first start: bench KL `0.00801`, chat KL `0.01414`. Reading: speed and quality differences between the two tables fall inside the same-table rerun spread, and cold-cache arms run at warm speed (short prompts, 1–8 req). We run the FP8 table.

## Run-to-run noise on this MoE model

- **Within one server (2026-12-04):** same request sent alone three times, greedy, 14 items, 560 prompt positions → 0 of 560 positions bit-equal between repeats, KL(top-5) mean `6.13e-2` and `5.59e-2`, identical generations `0/14` and `1/14`. With E069's `VLLM_MEOW_MOE_DET_ALIGN=1`: `560/560`, KL `0`, `14/14`. Cause: upstream Marlin MoE alignment places routes with an atomic counter (E069 card).
- **Between two server starts with `DET_ALIGN` on (table above):** chat KL(top-5) `0.026` (FP8) and `0.014` (BF16).
- **Scale vs 27B:** the Qwen3.8-27B noise levels on [`AGENTS.md`](../../AGENTS.md#how-patches-are-checked) are `1.72e-4` and `4.48e-4` (KL over top-20 decode logits). Different tool and metric, so only orders of magnitude compare: on this MoE model every quality check needs its own same-tool rerun floor and repeats.

## PLE table on NVMe vs in RAM (2026-12-05, two runs per arm)

Full vLLM set, LMCache off; only the PLE read path differs. Aggregate tok/s at 1/2/4/8:

| PLE read | Run | 1 req | 2 req | 4 req | 8 req |
|---|---:|---:|---:|---:|---:|
| **NVMe, E066 + E072 overlap** | 1 | 268.9 | 463.4 | 734.8 | 1,067.9 |
| **NVMe, E066 + E072 overlap** | 2 | 276.1 | 433.8 | 731.6 | 1,072.5 |
| **NVMe, page cache dropped before start** | 1 | 275.8 | 453.4 | 723.9 | 1,041.1 |
| **Pinned host RAM** | 1 | 273.8 | 452.6 | 755.1 | 1,065.7 |
| **Pinned host RAM** | 2 | 274.2 | 463.7 | 747.8 | 1,054.7 |

Pinned host RAM is upstream's `cpu_offload`, about 10.2 GiB per rank from the code.

Inside the run spread. Reading rows from NVMe hidden behind layer 0 (E072) matches RAM speed and leaves that RAM free (estimate, not measured: 2 × 10.2 GiB).

## Agent turns: a short turn on a long cached history (2026-12-05)

Server time to first token (ms), median of 3, for +50 and +200 new tokens on a cached parent of 16K / 64K / 128K tokens, LMCache attached. The last row is the min–max of the medians of 4 replicate runs:

| Config | 16K,&nbsp;+50 | +200 | 64K,&nbsp;+50 | +200 | 128K,&nbsp;+50 | +200 |
|---|---:|---:|---:|---:|---:|---:|
| vLLM set before E083/E084, no prefill graph list | 124 | 126 | 160 | 166 | 121 | 295 |
| + E083 lmcgate | 116 | 121 | 142 | 143 | 179 | 188 |
| + prefill graph list, tokmemo, lmcgate | 46 | 53 | 57 | 75 | 71 | 121 |
| + inblock | 42 | 53 | 51 | 55 | 65 | 117 |
| + max-num-batched-tokens 4352 | 45 | 53 | 52 | 54 | 66 | 123 |
| **Merged full set** | **43–45** | **54–61** | **50–54** | **54–59** | **62–67** | **69–73** |

"Prefill graph list" is upstream's `--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,128,256,512]}'`. The first five rows ran in one window on the pre-merge tree; the last row ran on the merged tree, where `128K +200` is lower (`69–73` vs `117–123 ms`; cause not examined).

## Long conversations with LMCache: failed restores (E085) and resident agents (E084)

- **Concurrent restores:** 6 agents × 140,000-token prefixes × 6 rounds (36 restores, one run/arm): without E085, 2 of 36 requests failed (LMCache *"Some keys not found during retrieve!"* 4, vLLM retrieve errors 4, internal errors 2). With E085 and `kv_load_failure_policy: recompute`: **0 of 36**. Merged full set: **0 of 36**.
- **Resident fill test:** unique-prefix agents added one by one, retention `4352`; max agents held fully on GPU at 140K / 180K tokens each: control `3 / 2`, with E084 B3 `4 / 3` (2026-12-05, pre-merge). The merged full set read `3 / 2` in the same test (smaller pool from `--max-num-batched-tokens 4352` and B4 on; not separated).
- **Restore correctness with E078 (chunk 1088, two rounds):** full load `4,352 / 4,352` tokens, `32 / 32` generated tokens identical, KL max `2.1e-5` and `1.1e-4` vs recompute. Tail load `13,056 / 15,232` tokens before E084 B4 (not re-measured with B4).

## Experiments

| Id | Question | Outcome |
|---|---|---|
| E059 | Uncensored switch: per-request direction removal at six GDN attention outputs with published direction file | Trial second name; missed quality gate |
| E065 | Bring-up and port of Qwen3.8-27B set to PR #71659 | Adopted: E065a, E045–E047, E058<br>Not adopted: E006a/b/c, E043, E044<br>N/A or upstream: E003, E005, E031, E042, E052, E053 |
| E065b | DFlash2 instead of MTP | Measured, not in production |
| E066 | Async PLE row reader | Adopted |
| E067 | Skinny-M BF16 dense GEMM | Adopted |
| E068 | MoE small-M C1–C3 | Not adopted |
| E069 | Same-server nondeterminism | Cause found; DET_ALIGN kept as test tool |
| E070 | Fused small-M MoE | Adopted |
| E071 | HC ops in GEMM epilogues | Adopted |
| E072 | PLE overlap; RAM row cache | Overlap adopted; RAM cache not adopted |
| E074 | Fused MoE round 2 | Adopted with cap 32 |
| E075 | L2 warm during all-reduce | Not adopted |
| E077 | Qwen4 serving parity | Adopted |
| E078 | LMCache on new KV group API | Adopted |
| E080 | Decode-step idle parts | Adopted |
| E081 | Fused MoE round 3 | Adopted |
| E083 | Agent-turn latency | Adopted |
| E084 | Retained-state eviction B3, last boundary state B4 | Adopted |
| E085 | Failed LMCache restores | Adopted |
| E091 | E070 retried nvcc per layer after failed build | Fixed in series; prod build already has libcudart.so link |
| E100 | Fused MoE round 4: mf6_fused at M ≤ 8 | Bit 32 adopted; bits 1, 2, 4, 8, 16, 64 not adopted |
| E105 | DFlash2 vs MTP after lossless changes; levers found along the way | DFlash2 trails MTP 3.8–5.1%<br>Adopted: E105c, f, g, h, i, k, n<br>Not adopted: E105b, d, e, j, l, m |
| E106 | AssertionError: Chained block copies at 4 requests | Cause found; guard adopted; a lookahead sub-case it missed, found the same day on the CPU rig, is closed by patch 44<br>Head fix: adopted |
| E106c | QSA attention tile table for sm_86 | Adopted |
| E106f | A QSA prefill logits budget that does not fit ends the engine | Adopted: the budget is halved instead |
| E106g | Resumed requests ended the engine on E083's inblock guard | Adopted: such a chunk takes one token, off the grid |
| E106h | With B4, a computed prompt held about twice its prompt's KV blocks | Adopted: side blocks only where LMCache stores, returned when stored |
| E115 | The next turn of a chat; batch work that steps aside | v2.4: E115a, d, e, f, g, l<br>v2.5: E115i, j, k, m<br>Not adopted: E115b, c, h |
| E116 | The disk cache drops conversations by class | Adopted in v2.5 |
| E117 | A cache server that hangs and comes back writes over other prompts | Fixed in v2.6 |
| E118 | The same classes in the cache's memory | Adopted in v2.6 |
| E119 | An agent's conversation stays on the cards for 15&nbsp;s | Adopted in v2.6 |
| E120 | Repairs from upstream, and requests that could end the engine | Adopted in v2.6 |
| E122 | The card memory of an ended engine | Fixed in v2.6: free within seconds |

<details>
<summary><strong>Deciding numbers of each experiment</strong></summary>

- **E059**: keyword refusal en 0.900 → 0.010 (n 100), zh 0.700 → 0.017 (n 60); chat KL(top-5) 0.1395 vs floor 0.0169; E059 card *Outcome: Trial second name (a = 1.5, via E079 code); missed quality gate*
- **E065**: step ladder rows 1–2
- **E065b**: E065b card; typev2 table
- **E066**: E066 card
- **E067**: 9.02 → 8.34&nbsp;ms
- **E068**: E068 card
- **E069**: noise section *Outcome: Cause found (MoE alignment); DET_ALIGN kept as test tool (−18 to −23% speed)*
- **E070**: E071 card A/B
- **E071**: E071 card A/B
- **E072**: E066 &amp; E072 cards
- **E074**: inside spread
- **E075**: inside spread
- **E077**: 35/35, 8/8
- **E078**: correctness above
- **E080**: 7.78 → 7.58&nbsp;ms *(means of 2)*
- **E081**: 7.60 → 7.47&nbsp;ms *(means of 2)*
- **E083**: turn table Outcome: Adopted *(all 4 parts)*
- **E084**: fill test
- **E085**: 2/36 → 0/36 Outcome: Adopted *(relock + recompute policy)*
- **E091**: nvcc runs 41 → 1 on failing stub; E091 card *Outcome: Fixed in series (12-05); prod build already has libcudart.so link*
- **E100**: 40 layers M=1 ~−3%, M=4 −2.1% *(microbench)*; E100 card *Outcome: Bit 32 adopted (v2); bits 1, 2, 4, 8, 16, 64 not adopted*
- **E105**: v2 levers table; cards *Outcome: DFlash2 trails MTP 3.8–5.1% (not adopted) Adopted (v2): E105c, f, g, h, i, k, n Not adopted: E105b (tools), d, e, j, l, m*
- **E106**: CPU replay 43 chains → 0; engine repro alive 10/10 with guard; E106 card *Outcome: Cause found (shared prefix ending mid-block in one schedule call); guard adopted (v2); a lookahead sub-case it missed, found the same day on the CPU rig, is closed by patch 44 (v2.1, 2026-12-12) Head fix (fitted draft-row correction): adopted (v2.1)*
- **E106c**: ten layers, 10 rows 28.0 → 19.9&nbsp;µs *(microbench)*; E106c card *Outcome: Adopted (v2.1)*
- **E106f**: engine at 512 MiB, utilization 0.92: failing case 10/10; E106f card *Outcome: Adopted (v2.2): the budget is halved instead*
- **E106g**: engine: 0 exits, 4 preemptions per session; CPU: 0 guard errors; E106g card *Question: Resumed requests ended the engine on E083's inblock guard (4 exits in production, 12-12); Outcome: Adopted (v2.2): such a chunk takes one token, off the grid*
- **E106h**: engine: 92-block prompt 210 → 118 blocks held; CPU: 100 PASS, 0 FAIL; E106h card *Question: With B4, a computed prompt held about twice its prompt's KV blocks (side blocks LMCache never stores); Outcome: Adopted (v2.3): side blocks only where LMCache stores, returned when stored*
- **E115h**: a full prompt step 419 → 389&nbsp;ms; a step of 1,400 tokens 163 → 181&nbsp;ms *(medians of 18 and 6 steps, 2026-12-22)*
- **E115k**: 8 of 8 places taken: 10.1 → 0.37&nbsp;s *(small test engine)*
- **E117**: 59 of 59 late objects held another prompt's state → 0 *(small test engine, from our records; [field notes](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/blob/main/FIELD_NOTES.md#11f-qwen4-35b-a3b-v24-to-v26-agents-beside-batch-work-2026-12-22-to-2026-12-23))*
- **E119**: first token beside seven batch conversations 665 → 359&nbsp;ms; batch work 465 → 444 tok/s
- **E122**: 6.9 GiB per card held for 120 to 150 s → free within seconds *(from our records)*

</details>

## Not tested

- One machine, one pair of RTX 3090 on PCIe without NVLink, TP2, with P2P through a PCIe switch ([`hardware/pcie-p2p.md`](../../hardware/pcie-p2p.md)). No other GPU, parallel size, NVLink, or CPU root-complex P2P.
- The PLE NVMe-vs-RAM result on a CPU with fewer than 12 cores, on another SSD, or with little free RAM for the page cache.
- One checkpoint (W4A16 routed experts, FP8 PLE table; BF16 table only in the A/B above).
- A vLLM source build of this tree; we ran on the merge base's precompiled library.
- One run per level in most arms; more than 8 concurrent requests; preemption (outside the E106g checks).
- Long-context prefill and decode beyond the turn table and fill test (12-05 tree only; not on this page).
- Output quality on task benchmarks (accuracy) for any patch; quality here is NLL and KL only.
- **v2 (2026-12-11):** levers are lossless by construction (proposal changes under rejection sampling, bit-identical kernels, proven exact head); this page has no NLL or KL comparison for them. Also untested: E105c with a token list other than ours; E105f rebuilt from `ext/` on a GPU.
- **v2.1 (2026-12-12):** no NLL or KL comparison either. E106c's tile table is not bit-identical to the default table (card: error against an fp32 reference the same); the head fix changes draft rows only.
- **v2.2 (2026-12-12):** not timed (the two fixes act only where v2.1 ended the engine). E106g's multimodal path on a real engine (CPU only).
- **v2.3 (2026-12-13):** not timed (no change of speed per request expected). E106h with mixed production traffic over days, image prompts on a GPU engine (CPU arms only), and a preemption of a request that has already written output on this build.
- **v2.4 to v2.6 (2026-12-22, 12-23):** the temperature-0 sweep, `typev2` and the sampled replay were not run. More than one run per version of the agent beside batch work on an empty store, two agents at once on the two cards, and v2.5 beside the longer batch answers were not measured either. Upstream without our patches was not run beside batch work: those tables compare our own versions only.
