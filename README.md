# vllm-small-batch-agent-opt

vLLM and LMCache patches—plus a coding-agent playbook—for **low-concurrency local agent and small-team serving**, built and measured at **1–8 parallel streams** on **2× RTX 3090 (PCIe P2P through a switch, no NVLink)**.

Most LLM serving tools target either personal desktop setups (`llama.cpp`, Ollama) or high-concurrency APIs: vLLM's `get_batch_defaults` (`vllm/engine/arg_utils.py`, PR #71659 head) sets `max_num_seqs=1024` on ≥70&nbsp;GiB GPUs (A100 excepted) and `256` on others (`"TODO: Tune the default values for other hardware"`). Below 128 concurrency on PCIe workstations, tiny-batch, PCIe, frontend, and cold-prefill stalls show up naked. We measured **1–8 concurrent requests** across three generations (neither `llama.cpp`, `SGLang`, nor >8 requests was measured here).

| Tier | Typical stack | Designed for | Scope &amp; defaults |
|---|---|---|---|
| **Desktop / personal** | llama.cpp, Ollama | Local personal use,<br>broad hardware | Built for local setup &amp; GGUF /<br>CPU+GPU offload; not measured here |
| **Small-batch agents**<br>*(this repo)* | **vLLM + LMCache**<br>*(2× 3090 PCIe,<br>1–8 reqs)* | **SMBs, studios,<br>labs &amp; agents** | Measured at 1–8 reqs: tiny-M kernels,<br>PCIe IPC, adaptive drafts, exact hits &amp; chunking |
| **Datacenter serving** | Stock vLLM, SGLang | High-concurrency APIs<br>*(≥256–1,024 reqs)* | vLLM defaults: 1,024 seqs (≥70&nbsp;GiB GPUs)<br>or 256 (untuned); SGLang not measured |

> **Live in production (since 2026-12-19; v4 since 20:11):** **Muse Glimmer 1.5 30B** (dense 52-layer sliding-window + global attention, NVFP4 + DFlash-2 + FP8 global KV, 262K context, 1,935,149-token KV pool). Previous stacks—**Qwen4-35B-A3B** (MoE + GDN, 2026-12-05 → 12-19) and **Qwen3.8-27B** (GDN + DFlash-2, until 2026-12-05)—remain archived below.
>
> **Companion repo:** Detailed measurements, charts, and field notes live in [vllm-small-batch-agent-notes](https://github.com/uraniumchonk/vllm-small-batch-agent-notes).

[Glimmer 1.5](#muse-glimmer-15-30b) · [Agent workload](#agent-workload-patterns) · [Other builds](#other-builds) · [Coding agent](#use-it-with-your-coding-agent) · [Previous stacks](#previous-stacks) · [Repo map](#whats-inside)

---

## Muse Glimmer 1.5 30B

Zero-fuzz vLLM patches on PR #71659 (head `23ead69`; 78 patches: the 49 of the Qwen4-35B-A3B set by relative path, then 29 for Muse Glimmer 1.5, starting with open draft PR #75696 by `ruanslv`) plus LMCache 0.5.6 (11 patches: 9 by relative path, then 2).

Full setup: [`muse-glimmer-1.5-30b/README.md`](muse-glimmer-1.5-30b/README.md) · Complete tables: [`muse-glimmer-1.5-30b/results/`](muse-glimmer-1.5-30b/results/README.md)

![Muse Glimmer 1.5 30B decode step time at 8 requests: 29.2 to 18.5 ms with live kernels (18.0 ms with 64K draft head)](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_step_time_by_stage_20261219.svg)

*Measured 2026-12-19 at 8 concurrent requests (3.2K context, official sampling). Live v4 keeps the 18.5 ms kernel set and drops the 64K pruned draft head for the full draft vocabulary (+7% accepted tokens/check for ~1–1.6% longer step; 19.5 ms at 8 requests on recorded agent replay).*

### Headline results &amp; honest trade-offs against Qwen4-35B-A3B

Glimmer reads all 30B dense weights for every token while Qwen4-35B-A3B activates about 3B, so raw decode on prose/mixed text and cold prefill are slower—while KV capacity, exact prefix hits, mixed-load responsiveness, and multimodal limits are better:

| Metric | Before / 35B ref | Glimmer 1.5 30B<br>*(v4, live)* | Main drivers |
|---|---|---|---|
| **Decode step (8 reqs)**<br>*(3.2K ctx, 12&#8209;19)* | 29.2&nbsp;ms<br>*(first TP2 setup)* | **18.5&nbsp;ms** *(live kernels)*<br>18.0&nbsp;ms *(64K head, v1–v3)* | • Sized DFlash block, no-wait plans<br>• Fused block end, 8-bit PCIe exchange<br>• Top-64 head, custom drafter attention |
| **Small agent turn TTFT**<br>*(16K / 64K / 160K, 1 req)* | v1.1 entrance:<br>239 / 345 / —&nbsp;ms | **+45 tok:** 40&nbsp;/&nbsp;51&nbsp;/&nbsp;76&nbsp;ms<br>**+134 tok:** 87&nbsp;/&nbsp;103&nbsp;/&nbsp;140&nbsp;ms | • Exact last-equal-token prefix hits<br>• Host hash, token &amp; template memo<br>• Prefill CUDA graphs (21 sizes) |
| **Short turns beside<br>48K cold read** | mix_load *(v1.1, 4 turns)*:<br>11.5–16.0&nbsp;s *(med 13.7&nbsp;s)*<br>stall *(v3)*: 1.23&nbsp;s med | mix_load *(v2–v4)*: **0.52&nbsp;s med**<br>stall *(v4)*: **0.38–0.40&nbsp;s med**<br>*(p90 0.61–0.64&nbsp;s, max 0.93&nbsp;s)* | • 2,048-tok mixed &amp; lone chunking<br>• 3 decode rounds + 50 ms late pick |
| **GPU KV pool**<br>*(262K max context)* | 562,153&nbsp;tokens<br>*(35B v2.3: = 2.1 contexts)* | **1,935,149&nbsp;tokens**<br>*(= 7.38 contexts of 262K)* | • FP8 KV on 13 global layers<br>• Trimmed decode graphs (11–14) |
| **Cold long prefill** | **13&nbsp;s at 131K** *(35B MoE)* | 38.7&nbsp;s at 105K, 59.0&nbsp;s at 149K<br>*(2.5–3.0K tok/s; 128K ~49–51&nbsp;s)* | 35B almost 4× faster<br>*(all 30B vs ~3B active)* |
| **typev2 decode (1 req)**<br>*(num / code / prose)* | 35B v2 *(12&#8209;11)*:<br>649&nbsp;/&nbsp;**534**&nbsp;/&nbsp;**257** | **982**&nbsp;/&nbsp;458&nbsp;/&nbsp;109&nbsp;tok/s | Glimmer peaks on numeric;<br>35B MoE leads prose &amp; mixed |
| **20 bug-fix tasks**<br>*(pre&#8209;v1, 1 run/task)* | 17 / 20 *(35B:<br>889 calls, 917,612 out)* | **17 / 20 solved**<br>*(717 calls, 425,087 out)* | Tied; ~1/3 fewer tok ex one<br>shared-fail task *(386K vs 571K)* |

![Muse Glimmer 1.5 30B small agent turns (+40 tokens): 512-token prefix grid vs exact prefix hits, median TTFT in ms](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_small_turn_ttft_20261219.svg)

*Direct to engine, +40 new tokens on 16K–160K cached histories (v1.1 512-token prefix grid vs v2 exact prefix hits, 2026-12-19, 1–8 parallel agents). Live v4 keeps exact hits and adds host memoization.*

<details>
<summary><strong>More Glimmer charts: mixed-load anti-stall (13.7 → 0.5 s) &amp; three generations on typev2</strong></summary>

![Muse Glimmer 1.5 30B short agent turns while a 48K cold prompt prefills: median TTFT drops from 13.74 s (range 11.5 to 16.0 s, 4 turns) to 0.52 s](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/glimmer_15_30b_mixed_load_stall_20261219.svg)

![Three generations on 2x RTX 3090: decode tok/s at 1 request by output type (Qwen3.8-27B, Qwen4-35B-A3B v2, Muse Glimmer 1.5 30B v4 live)](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/three_generations_typev2_1req_20261219.svg)

`typev2` at 1 request (per-stream decode tok/s, temp 0, 2 repeats; three test dates, no cross-date ratios):

| Type | 27B v2<br>*(11&#8209;28)* | 35B v2<br>*(12&#8209;11)* | **Glimmer v4**<br>*(12&#8209;19, live)* |
|---|---:|---:|---:|
| **numeric** | 507.4 | 649.4 | **981.7** |
| **code** | 434.4 | **533.9** | 457.6 |
| **mixed** | 164.7 | **322.9** | 161.3 |
| **prose** | 129.5 | **257.0** | 109.2 |
| **realjob&nbsp;†** | 281.5 | **371.7** | 158.3 |
| **chitchat&nbsp;†** | 106.2 | **244.9** | 164.3 |

† `realjob` and `chitchat` moved up to ~30% between repeat runs of the same build; on Glimmer's `realjob` at 8 requests, the two repeats read 280 and 749 tok/s (first cold, second from cache; 514.3 is their mean). Full 4- and 8-request aggregate columns live in [`muse-glimmer-1.5-30b/results/`](muse-glimmer-1.5-30b/results/README.md#three-generations-on-typev2-2026-11-28-12-11-12-19).

</details>

### Uncensored switch (per-request refusal direction)

One process serves both a normal and an uncensored model name: each request can remove published refusal directions at run time (`vllm_xargs {"meow_abl": a}`), with a proxy filter injecting the flag on the second name and stripping it from the plain name.

| Model | Refusal rate | Quality KL | Status &amp; card |
|---|---|---|---|
| **Muse Glimmer 1.5 30B**<br>*(a = 1, 2026&#8209;12&#8209;20)* | 20/20 → **3/60** *(effort low)*<br>57/60 → 39/60 *(no thinking)* | 0.020 benign KL5<br>*(top-1 96.1%)* | **Live** *(needs thinking effort)*<br>[Glimmer card J](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#j-uncensored-switch-07) |
| **Qwen4-35B-A3B**<br>*(a = 1.5, 2026&#8209;12&#8209;05)* | 90% → **1%**<br>*(keyword, 100 en)* | 0.14 chat KL5<br>*(floor: 0.017)* | Previous trial *(missed gate)*<br>[35B E059 card](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e059-per-request-refusal-direction-removal-uncensored-mode-redone-for-qwen4) |
| **Qwen3.8-27B**<br>*(2026&#8209;11&#8209;29)* | 91% → **12%**<br>*(judge-rated)* | 0.0048 harmless KL | Previous prod on 27B<br>[27B E059 card](qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode) |

---

## Agent workload patterns

Five bottlenecks repeated across every model generation we served at 1–8 parallel streams on PCIe multi-GPU hardware (nothing above 8 requests was measured here):

1. **Tiny-M kernels &amp; CUDA graph buckets** (`M = 1–32`): custom small-M GEMM/Marlin plans, fused block ends, no-wait attention planning, and draft counts sized to the 16- and 32-row step-time plateaus.
2. **PCIe without NVLink**: GeForce P2P over a PCIe switch (~26 GB/s/dir), FlashInfer PCIe IPC all-reduce/all-gather, copy-engine overlap on split prefill steps, and 8-bit partial-sum packing.
3. **Adaptive speculative decoding**: at 1–8 streams, speculative decoding produces 1.6 to 8.7 tokens per step depending on text predictability, stepping draft counts up for code/tool calls and down for harder prose.
4. **Small-increment multi-turn startup**: exact last-equal-token prefix hits, host hash/token/template memoization, and dense prefill CUDA graphs turn 199–402 ms entrance turns on 16K and 64K contexts into 40–103 ms (40 / 51 / 76 ms for +45 tokens across 15K–155K contexts).
5. **Anti-stall scheduling &amp; tiered cache eviction**: 2,048-token mixed &amp; lone chunking with 50 ms late step selection cut short-turn stalls beside a 48K cold read from 11.5–16.0 s (4 turns, med 13.7 s) to 0.52 s (`mix_load`), and from 1.23 s to 0.38–0.40 s (`stall`); earlier-turn sliding-window eviction stops idle 75K conversations from being flushed at 20% KV usage.

Full cross-model design write-up: [`agent-workload/README.md`](agent-workload/README.md) · PCIe P2P setup: [`hardware/pcie-p2p.md`](hardware/pcie-p2p.md)

---

## Other builds (quick lookup)

<a id="other-builds"></a>
Builds on similar consumer GPUs, ours and other people's. Each row links to its details below. Numbers come from each build's own page and benchmark, so compare them roughly.

| Build | GPUs | Model | Weights · KV | Drafter | 1 req | Our patches |
|---|---|---|---|---|---:|---|
| [This repo, live](#ob-ours-glimmer) | 2× 3090<br>*(PCIe, no NVLink)* | Glimmer&nbsp;1.5<br>30B *(v4)* | NVFP4<br>FP8 global&nbsp;·&nbsp;1.94M | DFlash&#8209;2<br>*(adaptive ≤15)* | 109–982<br>tok/s | — |
| [This repo, prev (35B)](#ob-ours-35b) | 2× 3090<br>*(PCIe, no NVLink)* | Qwen4&#8209;35B&#8209;A3B | W4A16 + BF16 PLE<br>BF16&nbsp;·&nbsp;562K | MTP 4<br>*(probabilistic)* | 340&nbsp;tok/s<br>*(temp&nbsp;0)* | — |
| [This repo, prev (27B)](#ob-ours-27b) | 2× 3090<br>*(PCIe, no NVLink)* | Qwen3.8&#8209;27B | AWQ-INT4<br>FP8&nbsp;·&nbsp;467K | DFlash2 W4A16<br>*(K=7)* | 130–507<br>tok/s | — |
| [TheInfamousJrod<br>27B, 4 GPUs](#ob-jrod-27b) | 4× 3090<br>*(2 NVLink pairs)* | Qwen3.8&#8209;27B | BF16<br>BF16&nbsp;·&nbsp;262K | DFlash2 Kapitsa<br>*(W4A16, k=11)* | 327&nbsp;tok/s | yes<br>*(8 patches)* |
| [TheInfamousJrod<br>27B, 2 GPUs](#ob-jrod-27b) | 2× 3090<br>*(1 NVLink pair)* | Qwen3.8&#8209;27B | official FP8<br>BF16&nbsp;·&nbsp;131K | DFlash2 Kapitsa<br>*(W4A16, k=11)* | 330&nbsp;tok/s | yes<br>*(8 patches)* |
| [TheInfamousJrod<br>35B, 2 GPUs](#ob-jrod-35b) | 2× 3090<br>*(1 NVLink pair)* | Qwen4&#8209;35B&#8209;A3B | NVFP4 + INT8 dense<br>BF16&nbsp;·&nbsp;602K | DFlash2<br>*(k=7)* | 340&nbsp;tok/s | no |
| [TheInfamousJrod<br>35B, 4 GPUs](#ob-jrod-35b) | 4× 3090, EP 4<br>*(2 NVLink pairs)* | Qwen4&#8209;35B&#8209;A3B | NVFP4 + INT8 dense<br>BF16&nbsp;·&nbsp;1.13M | DFlash2<br>*(k=7)* | 334&nbsp;tok/s | no |
| [TheInfamousJrod<br>35B, RTX 5090](#ob-jrod-35b) | 1× RTX 5090 | Qwen4&#8209;35B&#8209;A3B | NVFP4<br>NVFP4 QSA&nbsp;·&nbsp;1.12M | DFlash2<br>*(k=7)* | 480&nbsp;tok/s | no |

<details>
<summary>Details and sources</summary>

<a id="ob-ours-glimmer"></a>
**This repo, live (Muse Glimmer 1.5 30B, v4).** Live since 2026-12-19 (v4 since 20:11). Range over the six `typev2` prompt types at 1 request (prose 109, code 458, numeric 982; 220 tok/s on recorded agent replay), KV pool 1,935,149 tokens (7.38 × 262K). Patch set: [`muse-glimmer-1.5-30b/`](muse-glimmer-1.5-30b/).

<a id="ob-ours-35b"></a>
**This repo, previous (Qwen4-35B-A3B, v2.3).** Live 2026-12-05 to 2026-12-19. Aggregate tok/s at 1 request from the temperature-0 sweep of 2026-12-11 (v2 column; sampled replay 388–408 tok/s on v2–v2.1), KV pool 562,153 tokens (v2.2–v2.3). Patch set: [`qwen4-35b-a3b/`](qwen4-35b-a3b/).

<a id="ob-ours-27b"></a>
**This repo, previous (Qwen3.8-27B).** Live until 2026-12-05. Range over the six `typev2` prompt types at 1 stream (prose 130, numeric 507). Patch set: [`qwen3.8-27b/`](qwen3.8-27b/).

<a id="ob-jrod-27b"></a>
**TheInfamousJrod, Qwen3.8-27B** ([repo](https://github.com/TheInfamousJrod/qwen38-27b-sm86-tuning), read 2026-12-06). vLLM 0.34.0rc1; 1-request numbers are LocalMaxxing `reasoning-v1` with the Kapitsa drafter quantized by their own W4A16 packer (`code-v1`: 149–154 tok/s). They credit this repo for E006, E042, E043, E044, E045, E046, E052, and E058.

<a id="ob-jrod-35b"></a>
**TheInfamousJrod, Qwen4-35B-A3B** ([repo](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning), read 2026-12-06). Weights `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin W4A16 MoE on the 3090s) with dense layers in INT8 ("Turbo v4"); 1-request numbers are SPEED-Bench 1k at concurrency 1. These builds use their own patches, not ours.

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
- **MoE runs do not repeat bit for bit (35B).** Same-server repeats matched in 0 of 560 positions unless deterministic alignment (`E069`, 18–23% cost) is enabled; compare patches against a measured rerun floor.
- **Prefix caching + microbatches (`--enable-dbo`) can read stale KV on same-step hits.** Because `--enable-dbo` runs one half of each layer before the other, a short request hitting blocks that another request was filling in the same step answered from stale KV in **5 of 10 pairs** on Glimmer v1 (fixed by patch 14 in v1.1 so such hits wait one step; empty any LMCache store written during an affected run).
- **Silent KV corruption &amp; compiler/profiler traps.** Hybrid CoW de-duplication by `(device, data_ptr())` skipped shared views (`E031`); `torch.compile` froze trace-time shape checks (`E006a → E006c`); `nsys --cuda-graph-trace=node` inflated graph launches 58 → 954 µs.

### Reusable method &amp; measurement tools

- **Playbooks:** [`optimization-method`](skills/optimization-method/SKILL.md) (top-down profiling, hypothesis cards, switch-gated patches) and [`port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md) (including [`derive-constants.md`](skills/port-to-your-hardware/references/derive-constants.md)).
- **Scripts ([`skills/measurement`](skills/measurement/SKILL.md)):** [`step_probe.py`](skills/measurement/scripts/step_probe.py), [`logit_diff.py`](skills/measurement/scripts/logit_diff.py), [`typev2_bench.py`](skills/measurement/scripts/typev2_bench.py), plus [`traps.md`](skills/measurement/references/traps.md) and dead ends kept with their numbers.

---

## Previous stacks

<a id="qwen4-35b-a3b"></a>

### Qwen4-35B-A3B (2026-12-05 → 2026-12-19)

Previous production stack (49 zero-fuzz vLLM patches on PR #71659 `23ead69` + 9 LMCache 0.5.6 patches; W4A16 routed experts + NVMe PLE table, official BF16 from 12-14 to 12-19, FP8 before; MTP 4 probabilistic drafts at 1–2 reqs and 2 from 3 up).

- **Upstream → v2 (temp 0, 1 / 2 / 4 / 8 req):** 125 → **340**, 222 → **481**, 387 → **818**, 631 → **1,171 tok/s**
- **Sampled agent replay (1 req):** 339.7 (v1) → **387.9** (v2) → **408.2 tok/s** (v2.1); decode step **9.67 → 7.39 ms**
- **Short agent turn TTFT (128K cached):** +50 tok 121 → **62–67 ms**, +200 tok 295 → **69–73 ms**; KV pool **562,153 tokens** (v2.2–v2.3)

Full setup: [`qwen4-35b-a3b/README.md`](qwen4-35b-a3b/README.md) · Complete tables: [`qwen4-35b-a3b/results/`](qwen4-35b-a3b/results/README.md)

<details>
<summary><strong>Full Qwen4-35B-A3B charts &amp; version history (v1 → v2.3)</strong></summary>

![Qwen4-35B-A3B on 2x RTX 3090: upstream build without patches vs our patches (v2), aggregate tok/s at 1-8 requests](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_toks_upstream_vs_patches_20261211.svg)

![Qwen4-35B-A3B decode step time per patch stage: 9.7 to 7.4 ms (v2)](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/qwen4_35b_step_time_by_stage_20261211.svg)

- **v2.3** (2026-12-13 00:28 → 12-19 13:33): v2.2 + patch 49 (E106h), returning B4 side blocks once LMCache stores them so cold prompts no longer hold ~2× their KV blocks.
- **v2.2** (12-12 10:20 → 12-13 00:27): v2.1 + two engine-exit fixes (QSA prefill workspace halving E106f, resumed-request inblock guard E106g).
- **v2.1** (12-12 06:18 → 10:20): v2 + patches 44–46 (CoW guard completion, sm_86 QSA tile table, folded draft-head correction) and LMCache L1 24 GiB.
- **v2** (12-11 09:51 → 12-12 06:18): patches 28–43 (MTP 4 probabilistic drafts + block verify, 11 switches, CoW guard); first morning run rolled back until LMCache stores were emptied across draft-count switches.

</details>

<a id="previous-stack-qwen38-27b"></a>

### Qwen3.8-27B (until 2026-12-05)

First production stack (16 zero-fuzz vLLM 0.33.0 patches across v1/v2 + E059 + 5 LMCache 0.5.6 patches; AWQ-INT4 + DFlash2 W4A16 K=7).

- **Decode step (1 req, greedy):** 25.11–26.03 ms → **15.81–15.84 ms** *(6 runs)*
- **Per-stream decode (`typev2`, 6 types):** **+57–65%** at 1 stream, **+29–44%** at 4 streams *(numeric 312 → 507, code 269 → 434 tok/s)*
- **Agent-loop TTFT (29.5K turns):** p50 796 → **230 ms**, p90 1,247 → **538 ms**; KV pool 393,229 → **466,666 tokens**

Full setup: [`qwen3.8-27b/README.md`](qwen3.8-27b/README.md) · Complete tables: [`qwen3.8-27b/results/`](qwen3.8-27b/results/README.md)

<details>
<summary><strong>Full Qwen3.8-27B chart &amp; before/after table</strong></summary>

![Decode step time per stage, 25.1 to 15.8 ms](https://github.com/uraniumchonk/vllm-small-batch-agent-notes/raw/main/images/step_time_by_stage_20261128.svg)

| Metric | Before<br>*(0.33.0 unpatched)* | After<br>*(patch set v2)* | What drove it |
|---|---|---|---|
| **Agent-loop TTFT**<br>*(29.5K turns)* | p50 796&nbsp;ms<br>p90 1,247&nbsp;ms | **p50 230&nbsp;ms**<br>**p90 538&nbsp;ms** | **E031**: 64-token prefix hits + CoW copy fix |
| **Decode step**<br>*(1 req, greedy, 6 runs)* | 25.11–26.03&nbsp;ms | **15.81–15.84&nbsp;ms** | • v1: E003–E031, PCIe IPC *(18.25–18.31 ms)*<br>• v2: E042–E047, Triton GDN, E052, E053 |
| **GPU KV pool** | 393,229&nbsp;tokens | **466,666&nbsp;tokens**<br>*(+18.7%)* | **E005**: VLLM_KV_GROUP_SIZE=16 removes drafter padding |
| **LMCache L2 &amp; lookup** | 11.30 GB · 396.2&nbsp;ms | **6.39 GB · 30.7&nbsp;ms** | **E014** checkpointing (−43%) · **E033** local-skip |
| **Failed/aborted load** | died at 1st/2nd | **0 deaths** *(6/80)* | **E062**: backport of LMCache #5938 |

</details>

---

## What's inside

| Path | Contents |
|---|---|
| [AGENTS.md](AGENTS.md) | Entry point for coding agents: guardrails, routes, writing rules |
| [agent-workload/](agent-workload/README.md) | Cross-model design guide for <128-concurrency PCIe agent serving:<br>tiny-M kernels, PCIe IPC, adaptive drafting, exact hits, anti-stall |
| [hardware/pcie-p2p.md](hardware/pcie-p2p.md) | PCIe P2P on GeForce RTX 3090 without NVLink:<br>PCIe switch, open kernel modules with P2P patch, gains, traps |
| [scripts/](scripts/) | apply.sh (zero-fuzz patcher on scratch copy first)<br>and check-upstream.sh |
| [skills/](skills/) | Agent skills: apply-patch-set, port-to-your-hardware,<br>optimization-method, measurement, engine-internals |
| [muse-glimmer-1.5-30b/](muse-glimmer-1.5-30b/README.md) | **Live stack (v4):** 78 vLLM patches on PR #71659 (49 by path + 29),<br>11 LMCache 0.5.6 patches (9 by path + 2), Marlin launch generator,<br>OpenUncensored direction converter, chat template &amp; results |
| [qwen4-35b-a3b/](qwen4-35b-a3b/README.md) | **Previous (12&#8209;05 → 12&#8209;19):** 49 vLLM patches on PR #71659,<br>9 LMCache 0.5.6 patches, E059 direction file, ext/meow_gdn_split &amp; results |
| [qwen3.8-27b/](qwen3.8-27b/README.md) | **Previous (≤ 12&#8209;05):** 16 vLLM 0.33.0 patches, 5 LMCache 0.5.6<br>patches, earlier 0.28.0 patch, results &amp; step anatomy |

## Scope, acknowledgements &amp; license

One rig, one folder per model. The patches do not try to be general. Other GPUs, models, quantizations, and engine versions are untested and unsupported—hand the repo to your coding agent and let it adapt the method with [`skills/port-to-your-hardware`](skills/port-to-your-hardware/SKILL.md).

All of this stands on [vLLM](https://github.com/vllm-project/vllm) and [LMCache](https://github.com/LMCache/LMCache). Having PagedAttention, continuous batching, unified KV cache planning, speculative decoding hooks, structured outputs, tool/reasoning parsers, and the KV connector cleanly modularized let us focus on the low-concurrency PCIe last mile across three model generations instead of writing an engine from scratch. Huge thanks to both communities.

Patches were co-authored with coding agents (Claude, Codex, Grok, Gemini; credited per card), then reviewed, tested, and measured in production by us. Licensed under Apache-2.0 (same as vLLM and LMCache).
