# Low-concurrency agent &amp; small-team serving (<128 concurrency)

Cross-model engineering notes distilled from three generations on **2× RTX 3090 over PCIe P2P (no NVLink)** serving **1–8 parallel coding agents** with 16K–262K contexts, tools, and multimodal inputs:

1. **Qwen3.8-27B** (dense 48 GDN + 16 attention, AWQ-INT4 + DFlash-2, until 2026-12-05)
2. **Qwen4-35B-A3B** (MoE 30 GDN + 10 QSA + NVMe PLE + MTP, 2026-12-05 → 12-19)
3. **Muse Glimmer 1.5 30B** (dense 39 sliding-window + 13 global, NVFP4 + DFlash-2 + FP8 global KV, live since 2026-12-19)

---

## Why low-concurrency serving hits different bottlenecks

vLLM's own `get_batch_defaults` (`vllm/engine/arg_utils.py`, PR #71659 head) sets `max_num_seqs=1024` on GPUs with ≥70 GiB (A100 excepted) and `256` on other cards under `"TODO: Tune the default values for other hardware"`. Everything below was **measured at 1–8 concurrent requests** on 2× RTX 3090 (neither `llama.cpp`, `SGLang`, nor >8 requests was measured here); we expect smaller versions of the same gaps at 9–128 streams until the GPUs are saturated, and our comparison to high-batch serving is reasoning from those defaults rather than high-batch benchmarks:

| Bottleneck | High-batch reasoning<br>*(vLLM defaults: 256–1,024)* | Measured at 1–8 reqs<br>*(2× RTX 3090, PCIe)* | What solved it across our stacks |
|---|---|---|---|
| **1. Tiny-M kernels &amp; launches** | Large GEMMs should saturate SMs | M = 1–32 exposes launch &amp; sync overhead | Custom small-M GEMM / Marlin plans, fused block ends, no-wait attention plans, CUDA graph buckets |
| **2. Interconnect** | NVLink / large compute hides exchange | 104–139 PCIe all-reduces/step, exposed *(104 Glimmer, 139 27B)* | GeForce PCIe P2P (~26 GB/s/dir), IPC all-reduce/all-gather, copy-engine DBO, 8-bit partial-sum packing |
| **3. Speculative decoding** | Less helpful once steps are compute-bound | 1.6 to 8.7 tokens a step, by text | Adaptive draft counts sized to 16/32-row plateaus &amp; live text acceptance; full draft vocab when OOV hurts |
| **4. Multi-turn startup** | Amortized across deeper queues | 53–217 ms host work before step 1 &amp; grid re-read | Exact last-equal-token prefix hits, host hash/token/template memo, dense prefill CUDA graphs |
| **5. Mixed-load stalls &amp; KV eviction** | Deep batches absorb variance | Short turns waited 11.5–16.0 s beside 48K cold read; LRU flushed idle chats | 2,048-tok mixed + lone chunking, decode interleaving, 50 ms late step pick, earlier-turn SWA eviction |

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
- **Host-side re-work:** Jinja template rendering, re-tokenizing long prompts, and recomputing block hashes measured **53 to 217 ms** before GPU step 1 on Glimmer v1.1 entrance (16K and 64K contexts). Memoizing unchanged conversation segments, block hashes, and packed token IDs (`tokmemo,hostmemo`) plus 21 prefill CUDA graph sizes cut 199–402 ms entrance turns on 16K and 64K contexts to 40–103 ms (**40 / 51 / 76 ms** for +45 tokens across 15K–150K contexts on v4).

## 5. Anti-stall mixed scheduling &amp; tiered cache eviction

- **Never let one cold prompt monopolize the GPU.** At 1–8 streams, a single 48K cold read takes 15–17 s. In `mix_load` without mixed-load chunking (Glimmer v1.1), only 4 short turns fit beside a 48K cold read and waited **11.5 to 16.0 s** (median 13.7 s).
  - Capping mixed prompt steps to 2,048 tokens with 3 decode rounds (`VLLM_MEOW_MIX_CHUNK=2048`, `VLLM_MEOW_MIX_ROUNDS=3`, v2–v4) dropped `mix_load` short-turn median TTFT to **0.52 s** (max 0.77 s, 13 turns). In a separate `stall` probe (short turn every 0.4 s beside a 48K cold arrival), adding lone-prompt chunking (`VLLM_MEOW_MIX_ALONE=1`) and 50 ms late step pick (`VLLM_MEOW_LATE_MS=50`, v4) dropped median stalls from **1.23 s** (v3) to **0.38–0.40 s** (max 0.93 s).
  - Trade-off: in an 8-agent recorded-rhythm replay, total wall time ran 84.2 s (v1.1) → 82.1 / 83.3 s (`2048:3`) → 78.7 / 80.1 s (v3) and 78.7 / 81.0 s (v4; no change v3 → v4), while ≥5K cold prompts waited 7.7 to 11.8 s median vs 5.8 s unchunked.
- **Evict obsolete sliding windows before idle conversations.** In sliding-window models, every finished turn leaves behind window blocks that plain LRU treats as fresh; 50–100 turns of active agents can evict an idle 75K conversation at 20% KV usage. Evicting sliding windows older than the last two turns first cut simulated re-reads 376,543 → 212,201 tokens (939,743 → 212,201 at +64K) and let an idle 24.7K conversation survive 434 turns of 7 other agents.
- **Checkpoint non-attention states in LMCache &amp; isolate layouts.** Store recurrent/sliding-window/drafter states only every `K` chunks (e.g., `LMCACHE_MEOW_CKPT_K=16`) plus the prompt's last full chunk, set `kv_load_failure_policy=recompute`, and **always empty or separate LMCache L2 directories whenever KV grouping or draft layout changes** (cached recurrent states depend on draft count, and LMCache keys do not encode it).
