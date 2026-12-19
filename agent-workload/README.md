# Low-concurrency agent &amp; small-team serving (<128 concurrency)

Cross-model engineering notes distilled from three generations on **2× RTX 3090 over PCIe P2P (no NVLink)** serving **1–8 parallel coding agents** with 16K–262K contexts, tools, and multimodal inputs:

1. **Qwen3.8-27B** (dense 48 GDN + 16 attention, AWQ-INT4 + DFlash-2, until 2026-12-05)
2. **Qwen4-35B-A3B** (MoE 30 GDN + 10 QSA + NVMe PLE + MTP, 2026-12-05 → 12-19)
3. **Muse Glimmer 1.5 30B** (dense 39 sliding-window + 13 global, NVFP4 + DFlash-2 + FP8 global KV, live since 2026-12-19)

---

## Why stock datacenter serving stalls below 128 concurrency

Stock vLLM and SGLang assume hundreds of concurrent requests on NVLink clusters. At 500–1,024+ streams, large GEMMs saturate tensor cores, compute overlaps interconnect traffic, speculative decoding hurts aggregate throughput, and a 150 ms frontend pause disappears behind queueing. Drop to **1–32 active streams** on a PCIe workstation (SMBs, studios, research labs, local multi-agent rigs), and five different bottlenecks dominate the critical path:

| Bottleneck | High batch (500–1,024+, NVLink) | Small batch (1–8 reqs, PCIe) | What solved it across our stacks |
|---|---|---|---|
| **1. Tiny-M kernels &amp; launches** | Large GEMMs saturate SMs | M = 1–32 exposed launch &amp; sync overhead | Custom small-M GEMM / Marlin plans, fused block ends, no-wait attention plans, CUDA graph buckets |
| **2. Interconnect** | NVLink hidden behind compute | 80–104 PCIe all-reduces/step naked | GeForce PCIe P2P (~26 GB/s/dir), IPC all-reduce/all-gather, copy-engine DBO, 8-bit partial-sum packing |
| **3. Speculative decoding** | Disabled (hurts total tok/s) | Primary 2×–5× speed lever | Adaptive draft counts sized to 16/32-row plateaus &amp; live text acceptance; full draft vocab when OOV hurts |
| **4. Multi-turn startup** | Amortized across long queues | 150–400 ms re-tokenization &amp; grid re-read | Exact last-equal-token prefix hits, host hash/token/template memo, dense prefill CUDA graphs |
| **5. Mixed-load stalls &amp; KV eviction** | Batches absorb variance | 1 cold 48K prompt freezes 7 agents 15 s; LRU flushes idle chats | 2,048-tok mixed + lone chunking, decode interleaving, 50 ms late step pick, earlier-turn SWA eviction |

---

## 1. Tiny-M kernels, CUDA graphs, and step-time plateaus

- **Measure step time by row count, not just concurrency.** On Glimmer 1.5 30B (2× 3090), total decode step time plateaus at **16 rows** (14.2–15.7 ms) and **32 rows** (17.4–18.7 ms) before jumping to **25.6 ms at 48 rows** and **32.1 ms at 64 rows**. Putting 24 rows in a step pays the 32-row cost.
- **Eliminate CPU-GPU waits inside CUDA graph loops.** Upstream FlashInfer decode plan building waited on the GPU every step; moving the plan inputs off the sync path cut 0.5 ms/step on 27B (`E052`) and 2.7 ms/step at 8 requests on Glimmer (`VLLM_MEOW_PLAN_NO_WAIT=1`, 24.1 → 21.4 ms).
- **Capture only the decode graphs your schedule uses.** Trimming Glimmer's decode CUDA graphs from 24 shapes to the 11–14 shapes actually emitted by its adaptive draft table freed ~0.5 GiB per card (+94K KV tokens: 1,841,160 → 1,935,149). Every active `(batch, draft_count)` shape needs its own graph, or it falls into the next larger bucket (costing ~2.5 ms/step).
- **Keep switches out of `torch.compile` trace time.** AOT compile caches key on source code, not environment variables (`E006a → E006c`). Read runtime feature gates inside opaque custom ops.

## 2. PCIe multi-GPU without NVLink

- **Enable GeForce P2P first.** Two RTX 3090s behind a PCIe Gen4 switch with NVIDIA's open kernel modules + GeForce P2P patch sustain ~26 GB/s per direction (1.35 µs) instead of host-staged bounces ([`hardware/pcie-p2p.md`](../hardware/pcie-p2p.md)).
- **Fuse communication with surrounding elementwise ops and pack to 8 bits.** On Glimmer's 104 exchanges per step, fusing push/add/optional refusal projection/norms/residual (`VLLM_MEOW_GLIMMER_FUSE=1`) and packing partial sums in 8-bit groups of 32 (`VLLM_MEOW_GLIMMER_PACK=1`) cut 32-row exchange from 21.6 to 15.1 µs with negligible assistant-token drift (KL 0.0007, 99.38% top-1 alongside FP8 global KV).
- **Overlap prefill communication over copy engines (and guard same-step prefix hits).** Dual-batch overlap (`--enable-dbo --dbo-prefill-token-threshold 513`) with PCIe IPC over copy engines raised Glimmer's 60K cold prefill from ~2,700 to ~3,000 tok/s. Watch out for one subtle interaction: because `--enable-dbo` runs one half of each layer before the other, a short request hitting prefix blocks that another request is filling in the same step can read stale KV (5 of 10 pairs on Glimmer v1; defer such hits by one step via `VLLM_MEOW_UBATCH_GUARD`).

## 3. Adaptive speculative decoding for heterogeneous agent traffic

- **Match draft depth to both batch size and live acceptance.** Coding agents alternate between highly predictable tool calls / code edits (fit 1.9–2.6, up to 8.7 tokens/check at 15 drafts) and harder prose (fit 0.55–1.05, plateauing at 1.6–2.2 tokens/check).
- **Use a fast/slow schedule per batch size.** Glimmer v4 runs `15/15/9/7/5/4/3/3` drafts at 1–8 requests when recent acceptance (`min(accepted, 3)`) clears per-batch thresholds, and drops to `7/7/4/3/2/1/1/1` when text is hard to predict—gaining +26% on 2-request code and +11% on 3–4-request prose over a single fixed schedule.
- **Verify pruned draft heads on real agent traces.** On 35B MoE, a 64K pruned draft head helped cleanly (`E105c`); on Glimmer's 15-draft DFlash-2, 1.6–2.0% of real agent tokens lay outside the 64K list and broke long draft streaks early. Switching back to the full 202K head raised 15-draft acceptance +7.2% (3.435 → 3.683 tok/check) for +1–1.6% step time and freed 98 MiB/card.

## 4. Small-increment multi-turn startup

Agent loops commonly send 16K–160K of cached conversation history plus only 30–200 new tokens (a tool result or short follow-up). Two hidden costs dominate:

- **Prefix-grid rounding:** a 512- or 1,600-token prefix block forces the engine to recompute half a block on average every turn. Fine 64-token hits (`E031` on 27B: p50 TTFT 796 → 230 ms) and exact last-equal-token hits (`VLLM_MEOW_SWA_PARTIAL=1` on Glimmer: −55% to −73% direct TTFT across 1–8 parallel agents) eliminate tail recomputation.
- **Host-side re-work:** Jinja template rendering, re-tokenizing 160K prompts, and recomputing block hashes cost 100–300 ms on CPU before GPU step 1 starts. Memoizing unchanged conversation segments, block hashes, and packed token IDs (`tokmemo,hostmemo`) plus 21 prefill CUDA graph sizes cut Glimmer's 16K / 64K / 160K (+45 tok) entrance TTFT to **40 / 51 / 76 ms**.

## 5. Anti-stall mixed scheduling &amp; tiered cache eviction

- **Never let one cold prompt monopolize the GPU.** At 1–8 streams, a single 48K cold read takes 15–17 s and freezes every other agent if scheduled in 4,096-token chunks without decode interleaving (Glimmer v1.1: short turns waited 14.50 s median, 16.00 s max).
  - Capping both mixed and lone prompt steps to 2,048 tokens, interleaving 3 decode rounds, and picking the next step 50 ms before the running step finishes (`VLLM_MEOW_MIX_CHUNK=2048`, `VLLM_MEOW_MIX_ROUNDS=3`, `VLLM_MEOW_MIX_ALONE=1`, `VLLM_MEOW_LATE_MS=50`) cut short-turn median stalls beside a 48K cold read to **0.38–0.40 s** (max 0.93 s) and improved total wall time on an 8-agent replay (84.2 → 78.7 s).
  - Trade-off: large cold prompts (>5K new tokens) wait longer for their own first token (~11 s vs 5.8 s) when competing with active short turns.
- **Evict obsolete sliding windows before idle conversations.** In sliding-window models, every finished turn leaves behind window blocks that plain LRU treats as fresh; 50–100 turns of active agents can evict an idle 75K conversation at 20% KV usage. Evicting sliding windows older than the last two turns first cut simulated re-reads 376,543 → 212,201 tokens (939,743 → 212,201 at +64K) and let an idle 24.7K conversation survive 434 turns of 7 other agents.
- **Checkpoint non-attention states in LMCache &amp; isolate layouts.** Store recurrent/sliding-window/drafter states only every `K` chunks (e.g., `LMCACHE_MEOW_CKPT_K=16`) plus the prompt's last full chunk, set `kv_load_failure_policy=recompute`, and **always empty or separate LMCache L2 directories whenever KV grouping or draft layout changes** (cached recurrent states depend on draft count, and LMCache keys do not encode it).
