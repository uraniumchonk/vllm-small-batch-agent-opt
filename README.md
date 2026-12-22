# vllm-small-batch-agent-opt

vLLM and LMCache patches, plus a coding-agent playbook, for **a few agents at once on your own cards**. Built and measured at **1 to 8 requests** on **two RTX 3090 over PCIe, without NVLink**.

llama.cpp and Ollama are made for one person's machine; stock vLLM is made for servers. Between them sit the studio, the small company and the handful of coding agents: a few requests at a time, cards that are never full, and small costs that a big batch would hide. This repo works on that gap. Everything here was measured at 1 to 8 requests; up to about 128 we expect the same gaps, smaller, and have not measured them.

|  | Made for | Requests at once |
|---|---|---|
| llama.cpp, Ollama | one person's machine | one or a few |
| **This repo, on vLLM** | **studios, small companies, coding agents** | **1 to 8** |
| Stock vLLM | servers | 256 or 1,024 by default |

> **Live: Qwen4-35B-A3B v2.6**, 262K context, since 2026-12-23. In a test beside seven batch conversations an agent's next turn had its first token after **0.36 s** in the median; on v2.5 after 0.94 s.
>
> **Muse Glimmer 1.5 30B** stays ready to switch to, and the set for **Qwen3.8-27B** is kept below.
>
> Measurements, charts and field notes: [vllm-small-batch-agent-notes](https://github.com/uraniumchonk/vllm-small-batch-agent-notes).

[Qwen4-35B](#qwen4-35b-a3b) · [Glimmer 1.5](#muse-glimmer-15-30b) · [Agent workload](#agent-workload-patterns) · [Other builds](#other-builds) · [Coding agent](#use-it-with-your-coding-agent) · [Qwen3.8-27B](#previous-stacks) · [Repo map](#whats-inside)

---

## Qwen4-35B-A3B

The set has 65 vLLM patches on PR #71659 and 20 LMCache patches on 0.5.6. The experts run in W4A16, the 41 GB PLE table of n-grams is read from NVMe, and the model's MTP head drafts 4 tokens at 1 and 2 requests, 3 at 3 and 4, and 2 from 5 up.

Full setup: [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) · Complete tables: [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md)

![Qwen4-35B-A3B on 2x RTX 3090: upstream build without patches vs our patches (v2), aggregate tok/s at 1-8 requests](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_toks_upstream_vs_patches_20261211.svg)

*Upstream on 2026-12-05, our v2 on 2026-12-11. This sweep was not run on v2.6, which adds patches 44 to 65.*

| tok/s at temperature 0 | 1 request | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Upstream | 125 | 222 | 387 | 631 |
| Our patches | **340** | **481** | **818** | **1,171** |

- Recorded agent answers went from 339.7 tok/s in v1 to **408.2** in v2.1, one step from 9.67 to **7.39 ms** over the patch stages.
- First token on a 128K chat: 121 → **62–67 ms** for 50 new tokens, 295 → **69–73 ms** for 200.

### Agents beside batch work: v2.4 to v2.6

- **v2.4** (12-22 14:49): the next turn of a chat starts sooner. The host work of the last turn is not repeated, and a turn starts at the end of the answer just written.
- **v2.5** (12-22 17:55): batch work, the jobs nobody waits for, steps aside while somebody waits for an answer. The disk cache drops the agents' conversations last.
- **v2.6** (12-23 07:02): the same order in the cache's memory, and a card tier: an agent's conversation stays on the cards for 15 s after its answer. Also repairs for a cache server that hangs and comes back, and for single requests that could end the engine.

![Qwen4-35B-A3B: median first token of an agent's next turn beside seven batch conversations, 940 ms on v2.5, 665 ms on v2.6 with the card tier off, 359 ms on v2.6](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_agent_beside_batch_v25_v26_20261222.svg)

*One agent with 127K to 159K tokens of context, 22 turns, a load made from document text, one run per version, 2026-12-22.*

|  | v2.5 | v2.6 |
|---|---:|---:|
| Agent's first token, median | 940&nbsp;ms | **359&nbsp;ms** |
| Agent's first token, 9 in 10 under | 1,175&nbsp;ms | **625&nbsp;ms** |
| Agent's first token, worst | 1,524&nbsp;ms | **1,122&nbsp;ms** |
| Batch work, all seven | **466 tok/s** | 444 tok/s |
| Batch first token, median | **1.4&nbsp;s** | 2.3&nbsp;s |

- **What it costs:** batch work writes 5% less than on v2.5 while an agent is busy, and it nearly stops while the agent writes. In a test of v2.5 three batch answers fell from 757 to 27 tok/s together for that time; the agent's own answer rose from 230 to 392.
- **Not better everywhere:** the worst of the 22 turns took 1,122 ms with the card tier and 940 ms without it.
- **What it needs:** requests that say who they are, with `priority` and a tag for the cache ([how to send them](qwen4-35b-a3b/README.md#what-a-request-has-to-say)). Without them no request steps aside.
- **v2.4 against v2.3:** the first token of 24 real turns went from 403 to **201 ms** in the median, and all 24 were faster ([tables](https://github.com/uraniumchonk/vllm-small-batch-agent-notes#an-agent-beside-batch-work)).

<details>
<summary><strong>Step time by patch stage, and the older versions</strong></summary>

![Qwen4-35B-A3B decode step time per patch stage: 9.7 to 7.4 ms (v2)](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_step_time_by_stage_20261211.svg)

- **v2.3** (2026-12-13 00:28 → 12-19 13:33, 12-20 06:32 → 12:09, and 12-22 01:12 → 14:47): v2.2 + patch 49 (E106h), returning B4 side blocks once LMCache stores them so cold prompts no longer hold ~2× their KV blocks. The PLE table is Qwen's BF16 one since 12-14, FP8 before.
- **v2.2** (12-12 10:20 → 12-13 00:27): v2.1 + two engine-exit fixes (QSA prefill workspace halving E106f, resumed-request inblock guard E106g).
- **v2.1** (12-12 06:18 → 10:20): v2 + patches 44–46 (CoW guard completion, sm_86 QSA tile table, folded draft-head correction) and LMCache L1 24 GiB.
- **v2** (12-11 09:51 → 12-12 06:18): patches 28–43 (MTP 4 probabilistic drafts + block verify, 11 switches, CoW guard); first morning run rolled back until LMCache stores were emptied across draft-count switches.

</details>

---

## Muse Glimmer 1.5 30B

The set has 78 vLLM patches on PR #71659 and 11 LMCache patches on 0.5.6. It builds on the 35B's patches and, for the model file, on the open draft PR #75696 by `ruanslv`. It was live from 2026-12-19 13:33 to 12-20 06:30 and from 12-20 12:10 to 12-22 01:11; v4 stays installed and we switch to it at times.

Full setup: [`muse-glimmer-1.5-30b/README.md`](muse-glimmer-1.5-30b/README.md) · Complete tables: [`muse-glimmer-1.5-30b/results/`](muse-glimmer-1.5-30b/results/README.md)

![Muse Glimmer 1.5 30B: one decode step at 8 requests, 29.2 to 18.5 ms](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_step_time_by_stage_20261219.svg)

*8 requests, 2026-12-19. v4 runs at the 18.5 ms row.*

### What the patches changed

| Muse Glimmer 1.5 30B | Before | v4 |
|---|---:|---:|
| One step, 8 requests | 29.2&nbsp;ms | **18.5&nbsp;ms** |
| First token, small turn on a 16K chat | 239&nbsp;ms | **40&nbsp;ms** |
| First token, small turn on a 64K chat | 345&nbsp;ms | **51&nbsp;ms** |
| First token, small turn beside a 48K read | 13.7&nbsp;s | **0.5&nbsp;s** |

Medians on the same two cards, 2026-12-19. Before means the first two-card setup for the step and v1.1 for the turns.

### Next to Qwen4-35B-A3B

|  | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|
| KV pool | 562,153 tokens | **1,935,149 tokens** |
| Small turn on a 64K chat | 108&nbsp;ms | **103&nbsp;ms** |
| Small turn beside a long read | 0.81&nbsp;s | **0.40&nbsp;s** |
| Writing numbers | 649 tok/s | **982 tok/s** |
| Writing code | **534 tok/s** | 458 tok/s |
| Writing prose | **257 tok/s** | 109 tok/s |
| Reading a cold 100K prompt | **9,500 tok/s** | 2,700 tok/s |
| Private bug-fix tasks solved | 17 of 20 | 17 of 20 |
| Tokens written for them | 917,612 | **425,087** |

The 35B's numbers are from v2.3 and earlier; v2.6 was not run on these tests. Glimmer reads all of its 30B weights for every token, the 35B about 3B of them. One task that both failed took 346,784 of the 35B's tokens; without it the count is 570,828 against 385,944. [More rows, and where each number comes from](https://github.com/uraniumchonk/vllm-small-batch-agent-notes#honest-trade-offs-glimmer-15-30b-v4-vs-qwen4-35b-a3b-v23).

![Muse Glimmer 1.5 30B: first token after 40 new tokens on cached chats, 512-token grid against exact prefix hits](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_small_turn_ttft_20261219.svg)

*40 new tokens on a cached chat, direct to the engine, 2026-12-19.*

<details>
<summary><strong>More charts: turns beside a long read, three model generations</strong></summary>

![Muse Glimmer 1.5 30B: median first token of short turns beside a cold 48K prompt, 13.74 s without steps, 0.52 s with them](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_mixed_load_stall_20261219.svg)

![Three model generations on two RTX 3090: decode tok/s at 1 request by type of text](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/three_generations_typev2_1req_20261219.svg)

Decode tok/s by type of text, temperature 0, on 11-28, 12-11 and 12-19:

| 1 request | Qwen3.8-27B | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---:|---:|---:|
| numeric | 507.4 | 649.4 | **981.7** |
| code | 434.4 | **533.9** | 457.6 |
| mixed | 164.7 | **322.9** | 161.3 |
| prose | 129.5 | **257.0** | 109.2 |
| realjob&nbsp;† | 281.5 | **371.7** | 158.3 |
| chitchat&nbsp;† | 106.2 | **244.9** | 164.3 |

† These two move by up to 30% between runs of one build. 4 and 8 requests: [results](muse-glimmer-1.5-30b/results/README.md#three-generations-on-typev2-2026-11-28-12-11-12-19).

</details>

### Uncensored switch

One process serves a normal and an uncensored model name. A request switches the refusal direction on with `vllm_xargs {"meow_abl": a}`; a proxy adds the flag for the second name and strips it from the plain one.

| Refused | Before | After | Card |
|---|---:|---:|---|
| Muse Glimmer 1.5 30B | 100% | **5%** | [card J](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#j-uncensored-switch-07) |
| Qwen4-35B-A3B | 90% | **1%** | [card E059](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e059-per-request-refusal-direction-removal-uncensored-mode-redone-for-qwen4) |
| Qwen3.8-27B | 91% | **12%** | [card E059](qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode) |

Each model had its own questions and judge, so read along a row only. Glimmer needs a thinking effort: without thinking it goes from 95% to 65%. How much the normal answers change: [results](muse-glimmer-1.5-30b/results/README.md#quality-checks--uncensored-switch-2026-12-19--12-20) and the cards.

---

## Agent workload patterns

Five things cost time on every model we served at 1 to 8 requests:

1. **Tiny batches.** Kernels and graphs made for large batches waste time on 1 to 32 rows. We use own kernels for small batches, fused block ends, and draft counts that fill 16 or 32 rows.
2. **PCIe without NVLink.** The cards talk directly through a PCIe switch at about 26 GB/s per direction, and on Glimmer the exchange is packed to 8 bits.
3. **Drafting.** A step yields 1.6 to 8.7 tokens depending on the text, so the draft count follows the text.
4. **Small turns on long chats.** Prefix hits reach the last equal token on Glimmer and a grid of 64 tokens on the 35B, and hashes, tokens and templates are remembered between turns.
5. **Long reads beside short turns.** Glimmer reads prompts in steps of 2,048 tokens with decoding in between, and its old sliding windows leave the cache first, so idle chats stay.

Full cross-model design write-up: [`agent-workload/README.md`](agent-workload/README.md) · PCIe P2P setup: [`hardware/pcie-p2p.md`](hardware/pcie-p2p.md)

---

## Other builds (quick lookup)

<a id="other-builds"></a>
Builds on similar consumer GPUs, ours and other people's, at 1 request. Each row links to its details below. Numbers come from each build's own page and benchmark, so compare them roughly.

| Build | Cards | Model | Weights | Drafter | KV tokens | tok/s |
|---|---|---|---|---|---:|---:|
| [Ours, live](#ob-ours-35b) | 2× 3090 | Qwen4-35B-A3B | W4A16 | MTP | 551K | 340 |
| [Ours, kept](#ob-ours-glimmer) | 2× 3090 | Glimmer 1.5 30B | NVFP4 | DFlash-2 | 1.94M | 109–982 |
| [Ours, to 12-05](#ob-ours-27b) | 2× 3090 | Qwen3.8-27B | AWQ-INT4 | DFlash2 | 467K | 130–507 |
| [TheInfamousJrod](#ob-jrod-27b) | 4× 3090 | Qwen3.8-27B | BF16 | DFlash2 | 262K | 327 |
| [TheInfamousJrod](#ob-jrod-27b) | 2× 3090 | Qwen3.8-27B | FP8 | DFlash2 | 131K | 330 |
| [TheInfamousJrod](#ob-jrod-35b) | 2× 3090 | Qwen4-35B-A3B | NVFP4 | DFlash2 | 602K | 340 |
| [TheInfamousJrod](#ob-jrod-35b) | 4× 3090 | Qwen4-35B-A3B | NVFP4 | DFlash2 | 1.13M | 334 |
| [TheInfamousJrod](#ob-jrod-35b) | 1× 5090 | Qwen4-35B-A3B | NVFP4 | DFlash2 | 1.12M | 480 |

<details>
<summary>Details and sources</summary>

<a id="ob-ours-glimmer"></a>
**This repo, kept to switch to (Muse Glimmer 1.5 30B, v4).** Live from 2026-12-19 to 2026-12-22, with a break on 12-20. Range over the six `typev2` prompt types at 1 request (prose 109, code 458, numeric 982; 220 tok/s on recorded agent replay), KV pool 1,935,149 tokens (7.38 × 262K), FP8 on the global layers. Up to 15 drafts, by text. PCIe, no NVLink. Patch set: [`muse-glimmer-1.5-30b/`](muse-glimmer-1.5-30b/).

<a id="ob-ours-35b"></a>
**This repo, live (Qwen4-35B-A3B, v2.6).** Live since 2026-12-05, except while Glimmer ran (12-19 13:33 to 12-20 06:32, and 12-20 12:09 to 12-22 01:12). Aggregate tok/s at 1 request from the temperature-0 sweep of 2026-12-11 (v2 column; sampled replay 388–408 tok/s on v2–v2.1), KV pool 551,473 tokens (v2.4–v2.6), BF16. PLE table in BF16, 4 probabilistic MTP drafts, PCIe, no NVLink. Patch set: [`qwen4-35b-a3b/`](qwen4-35b-a3b/).

<a id="ob-ours-27b"></a>
**This repo, previous (Qwen3.8-27B).** Live until 2026-12-05. Range over the six `typev2` prompt types at 1 stream (prose 130, numeric 507). FP8 KV, drafter in W4A16 with 7 drafts, PCIe, no NVLink. Patch set: [`qwen3.8-27b/`](qwen3.8-27b/).

<a id="ob-jrod-27b"></a>
**TheInfamousJrod, Qwen3.8-27B** ([repo](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning), read 2026-12-06). vLLM 0.34.0rc1; 1-request numbers are LocalMaxxing `reasoning-v1` with the Kapitsa drafter quantized by their own W4A16 packer (`code-v1`: 149–154 tok/s), 11 drafts. Four cards are two NVLink pairs, two cards one pair; KV in BF16; the two-card build uses the official FP8 weights. They credit this repo for E006, E042, E043, E044, E045, E046, E052, and E058.

<a id="ob-jrod-35b"></a>
**TheInfamousJrod, Qwen4-35B-A3B** ([repo](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning), read 2026-12-06). Weights `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin W4A16 MoE on the 3090s) with dense layers in INT8 ("Turbo v4"); 1-request numbers are SPEED-Bench 1k at concurrency 1, 7 drafts. Two cards are one NVLink pair, four cards two pairs with expert parallelism over 4; KV in BF16, on the RTX 5090 NVFP4 for the QSA layers. These builds use their own patches, not ours.

Missing a build? Open an issue with the link.

</details>

---

## Use it with your coding agent

Clone the repo and point your agent at [`AGENTS.md`](AGENTS.md):

```text
Read AGENTS.md, what is this? is it safe?
```
```
Port this, make no mistake. 
```

[`AGENTS.md`](AGENTS.md) enforces three guardrails before touching anything:

1. **Inventory first** — inspects your GPUs, interconnect, model layout, and engine version, then lists which patches apply, which constants need re-deriving, and which patches to skip.
2. **Brief before running** — outlines the plan and asks before running benchmarks or restarting services.
3. **Isolated &amp; verified** — works only in a separate venv or copy, applies zero-fuzz diffs, stops on `CONFLICT`, and checks both speed and numerics before calling a change done.

---

## Key findings &amp; traps

### Findings beyond this rig

- **No NVLink does not mean no P2P.** GeForce RTX 3090s run peer-to-peer at ~26 GB/s per direction (1.35 µs) through a PCIe switch using NVIDIA's open kernel modules + the GeForce P2P patch ([`hardware/pcie-p2p.md`](hardware/pcie-p2p.md)).
- **Sliding-window turns flush idle long conversations.** Every finished turn leaves two sliding-window snapshots in LRU order; evicting windows older than the last two turns first cut simulated re-reads 376,543 → 212,201 tokens (939,743 → 212,201 at +64K).
- **A pruned draft vocabulary can backfire on real agent text.** Cutting Glimmer's draft head to 64K shaved ~0.2–0.3 ms/step, but 1.6–2.0% out-of-vocab agent tokens cut 15-draft runs short; returning to the full draft head raised acceptance +7.2% (3.435 → 3.683 tok/check) and freed 98 MiB/card.
- **The 20 GB PLE table does not need to sit in RAM (35B).** Reading rows from NVMe off the critical path matched pinned RAM on a 12-core CPU; fewer cores or slower SSDs differ ([details](qwen4-35b-a3b/README.md#before-you-change-these-for-your-machine)).
- **Priority in the queue is not enough for agents beside batch work.** Batch work also takes the steps, the places, the cache and the free blocks on the cards, so each needs its own rule ([field notes](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/blob/main/FIELD_NOTES.md#11f-qwen4-35b-a3b-v24-to-v26-agents-beside-batch-work-2026-12-22-to-2026-12-23)).
- **Pictures of a chat travel again with every turn.** Send each once and then by name with vLLM's own `--allowed-local-media-path`: with four programs between client and engine, a turn with 27 pictures went from 304 to 111 ms on a small test engine. Straight to the engine it saved nothing with six pictures ([how, and the trap](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/blob/main/FIELD_NOTES.md#pictures-and-videos-send-them-once)).
- **MoE runs do not repeat bit for bit (35B).** Same-server repeats matched in 0 of 560 positions unless deterministic alignment (`E069`, 18–23% cost) is enabled; compare patches against a measured rerun floor.
- **Prefix caching + microbatches (`--enable-dbo`) can read stale KV on same-step hits.** Because `--enable-dbo` runs one half of each layer before the other, a short request hitting blocks that another request was filling in the same step answered from stale KV in **5 of 10 pairs** on Glimmer v1 (fixed by patch 14 in v1.1 so such hits wait one step; empty any LMCache store written during an affected run).
- **Silent KV corruption &amp; compiler/profiler traps.** Hybrid CoW de-duplication by `(device, data_ptr())` skipped shared views (`E031`); `torch.compile` froze trace-time shape checks (`E006a → E006c`); `nsys --cuda-graph-trace=node` inflated graph launches 58 → 954 µs.

### Reusable method &amp; measurement tools

- **Playbooks:** [`optimization-method`](skills/optimization-method/SKILL.md) (top-down profiling, hypothesis cards, switch-gated patches) and [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md) (including [`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Scripts ([`skills/measurement`](skills/measurement/SKILL.md)):** [`step_probe.py`](skills/measurement/scripts/step_probe.py), [`logit_diff.py`](skills/measurement/scripts/logit_diff.py), [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py), plus [`traps.md`](skills/measurement/references/traps.md) and dead ends kept with their numbers.

---

## Previous stacks

<a id="previous-stack-qwen38-27b"></a>

### Qwen3.8-27B (until 2026-12-05)

First production stack (16 zero-fuzz vLLM 0.33.0 patches across v1/v2 + E059 + 5 LMCache 0.5.6 patches; AWQ-INT4 + DFlash2 W4A16 K=7).

- One step at 1 request: 25.1–26.0 → **15.8 ms**.
- Decode speed over six types of text: **57–65%** faster at 1 request, **29–44%** at 4. Numbers 312 → 507 tok/s, code 269 → 434.
- First token in the agent loop: 796 → **230 ms**. KV pool: 393,229 → **466,666 tokens**.

Full setup: [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md) · Complete tables: [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md)

<details>
<summary><strong>Full Qwen3.8-27B chart &amp; before/after table</strong></summary>

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/step_time_by_stage_20261128.svg)

| Qwen3.8-27B | Before | After |
|---|---:|---:|
| First token in the agent loop | 796&nbsp;ms | **230&nbsp;ms** |
| The same, p90 | 1,247&nbsp;ms | **538&nbsp;ms** |
| One step, 1 request | 25.1–26.0&nbsp;ms | **15.8&nbsp;ms** |
| KV pool | 393,229 tokens | **466,666 tokens** |
| LMCache on disk | 11.30 GB | **6.39 GB** |
| LMCache lookup | 396.2&nbsp;ms | **30.7&nbsp;ms** |

</details>

---

## What's inside

| Path | What it is |
|---|---|
| [AGENTS.md](AGENTS.md) | start here with a coding agent |
| [agent-workload/](agent-workload/README.md) | why a few requests are slow, and what helped on three models |
| [hardware/pcie-p2p.md](hardware/pcie-p2p.md) | GeForce cards talking over PCIe without NVLink |
| [scripts/](scripts/) | apply the patches, check them against upstream |
| [skills/](skills/) | five skills for coding agents |
| [qwen4-35b-a3b/](qwen4-35b-a3b/README.md) | **live**: 65 vLLM and 20 LMCache patches, results |
| [muse-glimmer-1.5-30b/](muse-glimmer-1.5-30b/README.md) | kept to switch to: 78 vLLM and 11 LMCache patches, results |
| [qwen3.8-27b/](qwen3.8-27b/README.md) | live to 2026-12-05: 16 vLLM and 5 LMCache patches, results |

## Scope, acknowledgements &amp; license

One rig, one folder per model. The patches do not try to be general. Other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it adapt the method with [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

All of this stands on [vLLM](https://github.com/vllm-project/vllm) and [LMCache](https://github.com/LMCache/LMCache). Having PagedAttention, continuous batching, unified KV cache planning, speculative decoding hooks, structured outputs, tool/reasoning parsers, and the KV connector cleanly modularized let us focus on the low-concurrency PCIe last mile across three model generations instead of writing an engine from scratch. Huge thanks to both communities.

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card), then reviewed, tested, and measured in production by us. Licensed under Apache-2.0 (same as vLLM and LMCache).
