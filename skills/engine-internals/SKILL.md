---
name: engine-internals
description: Load before you change, port or profile a patch in this repo. Index of the serving stack from the HTTP request down to kernels and the GPU link (vLLM 0.33 and PR #71659 with LMCache 0.5.6; a hybrid GDN model, a MoE and a dense sliding-window model; DFlash drafters, RTX 3090 sm86, tensor parallel 2), with what we measured at each layer and which reference to read.
---

# Engine internals, top to bottom

Every number in layers 1 to 7 was measured with Qwen3.8-27B on the rig in
[qwen3.8-27b/README.md](../../qwen3.8-27b/README.md) unless it is labelled "estimate, not
measured"; layers 8 and 9 say what differs for the two later models. Experiment ids (E###) point to rows in
[qwen3.8-27b/results/README.md](../../qwen3.8-27b/results/README.md). Read the layer you
are about to touch, then the layers directly above and below it.

## Layers

1. **Request path and process model** ->
   [references/01-stack-top-down.md](references/01-stack-top-down.md).
   An HTTP request passes the API server, the engine core (scheduler, KV cache manager,
   KV connector) and one worker process per GPU, which replays CUDA graphs and samples.
   On our rig a speculative decode step was 19.3–19.9 ms on 2026-11-04 (E022, E026;
   Ryzen 5 5600, 250 W), of which the target model's 64 layers take 14.2 ms of GPU
   time; the CPU critical path after the last host sync is 816 µs. 2026-11-28, one
   request, greedy, no LMCache: patch set v2 is 15.81–15.84 ms (min–max of
   `step_ms_wall`; Ryzen 9 5900X, 300 W). That layer split was not recomputed for v2.
   The scheduler and API server are not on the critical path at one request.

2. **Hybrid GDN KV cache** ->
   [references/02-hybrid-gdn-kv-cache.md](references/02-hybrid-gdn-kv-cache.md).
   48 Gated DeltaNet layers keep a fixed-size recurrent state per request; 16 attention
   layers keep KV per token; the drafter adds 5 sliding-window layers. vLLM groups layers
   of equal spec into KV cache groups and picks the group size from the smallest bucket,
   which E005 overrides (KV pool 396,364 → 488,000 tokens, E005 alone, no LMCache,
   2026-11-03). 2026-11-28 pools are in
   [02](references/02-hybrid-gdn-kv-cache.md). Read before touching group
   size, block size, align mode or anything that changes the KV layout.

3. **Speculative decoding with DFlash2** ->
   [references/03-spec-decode-dflash.md](references/03-spec-decode-dflash.md).
   The target verifies 8 tokens per request per step; the drafter proposes 7 in one
   non-causal forward and reads the full lm_head again (2026-11-28 v2: an NVFP4 copy,
   E044). Step time does not follow the
   acceptance rate, so prose (acceptance about 6%) gains little. Read before touching the
   drafter, its attention backend, the verify width or the rejection sampler.

4. **LMCache multiprocess server** ->
   [references/04-lmcache-mp.md](references/04-lmcache-mp.md).
   A separate server process holds KV and GDN state per 1600-token chunk in host RAM (L1)
   and on disk (L2), split into attention, GDN and drafter object groups. E014 stores GDN
   and drafter objects only at checkpoint chunks. Read before touching the connector,
   chunk size, object groups or anything that changes the KV layout.

5. **Kernels on Ampere sm86** ->
   [references/05-ampere-sm86.md](references/05-ampere-sm86.md).
   No fp8 tensor cores (E003 decodes fp8 KV in software for Triton), poor cuBLAS choices
   at small M (E006), Marlin W4A16 near memory bandwidth at M=8. The clocks in
   [05](references/05-ampere-sm86.md) were read under a 250 W cap; since 2026-11-17
   the cap is 300 W; power-limit and unlock A/B in
   `qwen3.8-27b/results/README.md` (Dead ends, last paragraph). Read before writing or
   swapping a kernel.

6. **torch.compile and CUDA graphs** ->
   [references/06-torch-compile-cuda-graphs.md](references/06-torch-compile-cuda-graphs.md).
   Python branches in model code are fixed at trace time; run-time dispatch needs a
   custom op (E006c). The 0.33 compile cache keys on source, not on environment
   variables. Profilers inflate graph launch time. Read before adding any shape- or
   switch-dependent code path to the model.

7. **Multi-GPU communication** ->
   [references/07-multi-gpu-communication.md](references/07-multi-gpu-communication.md).
   139 all-reduces per step over PCIe gen4 x16 between two GPUs; custom all-reduce 8.19 µs
   vs FlashInfer PCIe IPC 3.30 µs per 80 KB call (E022). Read before changing the
   tensor-parallel size, the all-reduce backend or the GPU topology.

8. **Qwen4-35B-A3B (MoE, PLE table, MTP)** -> the
   [model README](../../qwen4-35b-a3b/README.md) and its cards. What differs from the
   layers above: 256 routed experts (8 per token) at M ≤ 32 per step, where the upstream
   path is a chain of small launches (fused into one kernel by E070, E074, E081); BF16 dense
   layers are the largest kernel class at one request (E067, E071); a 20.48 GB FP8 n-gram
   table (PLE) is read from NVMe every step, and the read is hidden behind layer 0 with no
   stream synchronize (E066, E072), which measured the same as holding the table in pinned
   RAM; MTP 2 drafts with the model's own head instead of a separate drafter (DFlash2 was
   faster on numeric prompts and slower at 2–8 requests, results page). The new KV group API
   of the PR (GDN, PLE, QSA, indexer and MTP groups) needs LMCache E078.
   2026-12-11 (v2, cards E100–E106): MTP drafts 4 tokens at 1–2 requests and 2 from 3 up,
   sampled from a row cut to the request's top-k / top-p, with block verification (E105g);
   the drafter's head keeps 64K of the vocabulary (E105c) and its input projections are
   replicated (E105i); at one request a step then ran 5 NCCL all-gathers and 2 broadcasts of
   small tensors (about 79 µs of kernels and gaps on rank 0), now FlashInfer IPC all-gathers
   (E105k). The GDN verify of the 4–5 token rows on SM86 used 16 CTAs at one request; E105f
   splits V over up to 4 CTAs. The per-token fp32 GDN state stores (1 MB per layer per token
   at 16 heads) are most of what is left of that op (0.070 ms of 0.315 ms at M=4 over 30
   layers). Engine-core scheduler: a copy-on-write copy for a partial prefix hit is queued at
   schedule time and runs before the step's forward, so a block taken in the same schedule
   call is not written yet when it is copied (E106, vLLM #69899). With speculative decoding the
   lookahead allocation also takes a block one call before the chunk that fills and keys it, so a
   guard has to mark blocks when they are keyed as well as when they are taken (E106 patch 44,
   2026-12-12, v2.1). 2026-12-12 (v2.1): on sm_86 the QSA kernel falls back to a tile table tuned
   on GB300; E106c gives 5–24 rows their own split-K tiles. 2026-12-12 (v2.2): a running request's
   block table is append-only, so a chunk that needs E083's inblock checkpoint column of the block
   before it (a preempted request replaying its output after the prompt's tail stop) cannot get it;
   E106g gives such a chunk one token, off the 64-token grid. Each QSA prefill call asks for its
   whole logits budget as one block; E106f halves it when that allocation fails. 2026-12-13
   (v2.3): with E084's B4 and a positive retention interval, every prefill chunk whose checkpoint
   lies inside a block holds one side block per Mamba group to the request's end, though LMCache
   (`LMCACHE_MEOW_CKPT_K=4`) stores only every 4th boundary and the prompt's last full block, so a
   computed prompt holds about twice its prompt's KV blocks; E106h takes side blocks only where
   the connector stores and returns them when stored (a 92-block prompt: 210 → 118 blocks). Since
   2026-12-14 we run `LMCACHE_MEOW_CKPT_K=16`. 2026-12-22 (v2.5): every request of a step waits for the
   whole step, and with more requests fewer tokens are drafted for each, so batch work beside an agent
   can halve its speed; E115j leaves batch work out of most steps while a request with priority 0 can run,
   and E115k takes the place or the blocks of the newest lower-priority one. 2026-12-23 (v2.6): a free block
   keeps its content until it is handed out, so between two turns batch work takes an agent's blocks;
   E119 hands them out last for 15 s and admits batch work only beside them, at most half of the pool.

9. **Muse Glimmer 1.5 30B (dense, sliding windows, DFlash-2)** -> the
   [model README](../../muse-glimmer-1.5-30b/README.md) and [its cards](../../muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md). What differs from the
   layers above (2026-12-19):
   - **KV.** 13 of 52 layers are global, 39 and the drafter see 2,048 tokens. There is no recurrent
     state, so a hit may end at any token, but only where the window before it is still cached. The
     global layers hold FP8 keys and values and the window layers BF16; they share one block pool, so a
     block is 512 tokens for the first and 256 for the second, paged at 64 for FlashInfer (card F,
     [LMCache](../../muse-glimmer-1.5-30b/lmcache/v0.5.6/README.md)).
   - **Steps.** Cost follows the rows a step computes: 14.2 ms for 8, up to 15.7 for 16, up to 18.7
     for 32, 32.1 for 64; 592 ms for a prompt part of 2,048. Draft counts fill 16 or 32 rows (card D),
     prompt parts are cut at multiples of 64 (card B).
   - **Two cards.** A block ends with a partial sum on each card. Up to 32 rows one kernel exchanges it
     in 8 bits (32 rows 15.1 µs, 21.6 in BF16) and does the norms and the residual behind it. Prompt
     steps run in two halves, and the exchange of one half goes over the copy engines beside the
     matrix products of the other (card B).
   - **Scheduler.** With several callers it decides what a short turn waits for: a step is chosen while another runs, so a newcomer waits for the
     rest of one and all of the next unless the choice is made late (card G).
   - **Host.** At 146K tokens of context about half of the time before a small turn's step was work over
     the whole conversation (template, token ids, block hashes); what did not change since the last turn
     is reused now (card H).

## Related

- Step breakdown with all tables: [step-anatomy.md](../../qwen3.8-27b/results/step-anatomy.md).
- How to measure each layer without fooling yourself: [measurement](../measurement/SKILL.md).
- How these facts map onto another GPU or model: [port-to-your-hardware](../port-to-your-hardware/SKILL.md).
