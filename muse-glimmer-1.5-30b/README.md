# Muse Glimmer 1.5 30B on 2× RTX 3090

vLLM and LMCache patches for **Muse Glimmer 1.5 30B** (dense 52-layer transformer: 39 sliding-window + 13 global attention layers, NVFP4 weights, 5-layer DFlash-2 drafter, FP8 global KV) served at **1–8 concurrent agent streams** on 2× RTX 3090. Replaced Qwen4-35B-A3B across five versions on **2026-12-19** (**v1** 13:33, **v1.1** 14:36, **v2** 17:07, **v3** 18:51, **v4** since **20:11** — exact prefix hits, mixed + lone chunking, 50 ms late step selection, host memoization, full draft vocab, adaptive drafts, 64 images, 256-frame videos).

Agents: [`AGENTS.md`](../AGENTS.md) · Cross-model guide: [`agent-workload/`](../agent-workload/README.md) · All tables: [`results/`](results/README.md)

[Scope](#scope-one-model-one-rig) · [Index &amp; results](#index) · [Test rig](#test-rig) · [Production flags](#production-flags) · [Switches](#production-environment-switches) · [Before you change](#before-you-change-these-for-your-machine) · [Checks](#checked-on-2026-12-20-v4)

---

## Scope: one model, one rig

- **Model:** Muse Glimmer 1.5 30B — dense 52 layers (39 sliding-window of 2,048 tokens : 13 global attention layers), hidden 6,656, FFN 19,968, 32 query / 2 KV heads of 128, vocab 202,048, sandwich norms, gated attention, 1M max context (served at 262,144).
  - **Checkpoints (Apache-2.0):** NVFP4 target and 5-layer DFlash-2 assistant from the Hugging Face collection [meta-models/muse-glimmer-15](https://huggingface.co/collections/meta-models/muse-glimmer-15). On RTX 3090 (`sm_86`), NVFP4 weights execute as W4A16 Marlin and vision MXFP8 layers as W8A16.
  - **Chat template:** Meta's template always reasons (`low`/`medium`/`high`/`xhigh`, default `xhigh`). Our modified Apache-2.0 template ([`vllm/pr71659-23ead69/templates/chat_template_glimmer.jinja`](vllm/pr71659-23ead69/templates/chat_template_glimmer.jinja)) defaults thinking off when no effort is sent, maps thinking-on without an explicit effort to `high`, and indexes tool-call names to remove O(N²) lookup overhead in long histories.
  - **Uncensored direction (optional, per request):** converted from [OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) (`abliteration_edit.safetensors`, Apache-2.0) via [`vllm/pr71659-23ead69/directions/`](vllm/pr71659-23ead69/directions/); we ship the converter script only, not the weights.
- **Machine:** 2× RTX 3090 (`sm_86`, 300 W unlocked), TP2 over PCIe Gen4 switch with GeForce P2P enabled (no NVLink, [`hardware/pcie-p2p.md`](../hardware/pcie-p2p.md)), Ryzen 9 5900X, 125 GB RAM.

Why these patches exist for this setup:

- **No vLLM release included Glimmer 1.5 on 2026-12-19** → builds on PR #71659 (`23ead69`) with **78 patches: the 49 of the Qwen4-35B-A3B set by relative path, then 29 for Muse Glimmer 1.5**, starting with open draft PR #75696 by `ruanslv` (read 2026-12-20).
- **Dense 30B over PCIe at M = 1–32** exposes 104 exchanges/step, FlashInfer decode plan GPU waits, oversized DFlash blocks, and un-tuned small-M Marlin launches → cut 8-request step time from **29.2 to 18.5 ms** (live kernels).
- **Multi-turn coding agents at 16K–262K** hit 512-token prefix rounding, 53–217 ms host work before step 1, 11.5–16.0 s head-of-line stalls behind 48K cold reads, and LRU eviction of idle chats by old sliding windows → solved across our five 2026-12-19 versions (v1, v1.1, v2, v3, v4).

We test no other model, GPU, quantization, or parallel size, and we do not support them. To adapt this to another machine, use [`skills/port-to-your-hardware`](../skills/port-to-your-hardware/SKILL.md).

---

## Index

| Engine | Folder | Patches | Status |
|---|---|---|---|
| **vLLM PR #71659**<br>*(head 23ead69 + PR #75696)* | [vllm/pr71659&#8209;23ead69](vllm/pr71659-23ead69/README.md) | **78 patches:**<br>• 49 of Qwen4-35B-A3B set *(by relative path)*<br>• 29 for Muse Glimmer 1.5 *(E112-01 .. E112-29)*<br>• Marlin launch generator + plans.json<br>• OpenUncensored converter &amp; chat template | **Live (v4)**<br>*(since 2026&#8209;12&#8209;19)* |
| **LMCache 0.5.6** | [lmcache/v0.5.6](lmcache/v0.5.6/README.md) | **11 patches:**<br>• 9 by relative path *(35B set)*<br>• 2 for Muse Glimmer 1.5 *(window groups &amp; page view)* | **Live**<br>*(since 2026&#8209;12&#8209;19)* |

### Summary of measured results (2026-12-19)

| Metric | Before / ref | Glimmer 1.5 30B *(v4)* | Details |
|---|---|---|---|
| **Decode step (3.2K)**<br>*(1 / 4 / 8 reqs)* | 20.5 / 25.4 / 29.2&nbsp;ms<br>*(first TP2 setup)* | **15.4 / 18.4 / 18.5&nbsp;ms**<br>*(live kernel set)* | • Full draft vocab in v4 (+7.2% acc vs 64K head)<br>• Agent replay: 15.7 / 19.1 / 19.5&nbsp;ms at 1&nbsp;/&nbsp;4&nbsp;/&nbsp;8 |
| **Small-turn TTFT**<br>*(16K / 64K / 160K, 1 req)* | v1.1 entrance:<br>239&nbsp;/&nbsp;345&nbsp;/&nbsp;—&nbsp;ms | **+45 tok:** 40&nbsp;/&nbsp;51&nbsp;/&nbsp;76&nbsp;ms<br>**+134 tok:** 87&nbsp;/&nbsp;103&nbsp;/&nbsp;140&nbsp;ms | • Direct 1–8 req (+40 tok): −55% to −73%<br>• Exact prefix hits + host memo + token counter |
| **Short turns beside<br>48K cold read** | mix_load *(v1.1, 4 turns)*:<br>11.5–16.0&nbsp;s *(med 13.7&nbsp;s)*<br>stall *(v3)*: 1.23&nbsp;s med | mix_load *(v2–v4)*: **0.52&nbsp;s med**<br>stall *(v4)*: **0.38–0.40&nbsp;s med**<br>*(p90 0.61–0.64&nbsp;s, max 0.93&nbsp;s)* | • 2,048 mixed + lone chunks, 3 decode rounds,<br>  50&nbsp;ms late pick; 48K prompt 15.3 → 16.0&nbsp;s |
| **GPU KV pool**<br>*(262K max context)* | 562,153&nbsp;tokens<br>*(35B v2.3: = 2.1 contexts)* | **1,935,149&nbsp;tokens**<br>*(= 7.38 contexts of 262K)* | • FP8 global KV + trimmed decode graphs<br>• 24,630/24,630 across 4 stress runs *(22,950 at 100%)* |
| **Honest trade-off vs 35B** | 35B cold 131K: **13&nbsp;s**<br>35B replay: **388–408&nbsp;tok/s** | Cold 105K/149K: 38.7/59.0&nbsp;s<br>Replay: 220&nbsp;tok/s | • All 30B vs ~3B active; different req sets; 128K ~49–51&nbsp;s<br>• 20 tasks *(pre&#8209;v1, 1 run)*: 17/20 tied *(~1/3 fewer tok ex shared fail)* |

Full tables and raw-file basis: [`results/README.md`](results/README.md).

---

## Test rig

### Hardware &amp; software stack

| Component | Configuration |
|---|---|
| **GPUs** | 2× RTX 3090 (sm_86), TP2 over PCIe, 300 W unlocked, no NVLink bridge |
| **GPU interconnect** | PCIe Gen4 switch (Broadcom PEX88096), nvidia-smi topo PXB; ~26 GB/s/dir.<br>Driver 610.43.02, NVIDIA open kernel modules + GeForce P2P patch ([hardware/pcie-p2p.md](../hardware/pcie-p2p.md)) |
| **CPU / RAM** | Ryzen 9 5900X, 125 GB |
| **Engine stack** | vLLM PR #71659 base (23ead69): 78 patches (49 of Qwen4-35B-A3B by relative path, then 29 for Muse Glimmer 1.5);<br>PyTorch 2.14.0+cu132, FlashInfer 0.7.6, Triton 3.8.0, Python 3.12.3 |
| **KV connector** | LMCacheMPConnector (kv_both, kv_load_failure_policy: recompute) |
| **LMCache L2** | nixl_store_dynamic (POSIX, direct I/O), chunk 1,024, L1 24 GiB,<br>checkpoint every 16th chunk + prompt end (LMCACHE_MEOW_CKPT_K=16) |

### Production flags

**vLLM server flags** (FP8 KV on the 13 global layers, BF16 on the 39 sliding-window layers):

```bash
--tensor-parallel-size 2 \
--max-model-len 262144 \
--gpu-memory-utilization 0.94 \
--kv-cache-memory-bytes 9648996352 \
--kv-cache-dtype fp8 \
--kv-cache-dtype-skip-layers sliding_window \
--max-num-seqs 8 \
--max-num-batched-tokens 4096 \
--attention-backend FLASHINFER \
--enable-dbo \
--dbo-prefill-token-threshold 513 \
--dbo-decode-token-threshold 1000000 \
--limit-mm-per-prompt '{"image":64,"video":1}' \
--media-io-kwargs '{"video":{"num_frames":256,"fps":2}}' \
--enable-prompt-tokens-details \
--reasoning-parser muse \
--tool-call-parser muse \
--enable-auto-tool-choice \
--chat-template <path-to/chat_template_glimmer.jinja> \
--default-chat-template-kwargs '{"current_date":""}' \
--speculative-config '{"method":"dflash","model":"<path-to/Muse-Glimmer-1.5-30B-NVFP4-assistant>","num_speculative_tokens":15,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block","num_speculative_tokens_per_batch_size":[[1,2,15],[3,3,9],[4,4,7],[5,5,5],[6,6,4],[7,8,3]]}' \
--compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,96,128,192,256,320,384,448,512]}' \
--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":<lmcache-port>}}'
```

**LMCache server flags:**

```bash
--chunk-size 1024 \
--separate-object-groups \
--l1-size-gb 24 \
--l2-store-policy default
```

### Production environment switches

**vLLM process (v4):**

```bash
# Allocator, PCIe P2P, IPC collectives, and copy-engine DBO prefill overlap
PYTORCH_ALLOC_CONF=expandable_segments:True
NCCL_P2P_DISABLE=0
NCCL_P2P_LEVEL=PXB
NCCL_CUMEM_ENABLE=0
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
VLLM_MEOW_DBO_IPC=1
VLLM_MEOW_DBO_ALIGN=64
VLLM_MEOW_CE_AR=1
VLLM_MEOW_DBO_COMM_SMS=0
VLLM_MEOW_TP_SAMPLE_BCAST=1
VLLM_MEOW_IPC_AG=1

# Kernels, 8-bit exchange, top-64 head, no-wait plans, memory compactness
VLLM_MEOW_MARLIN_G15=<built/meow_g15.so>         # build from vllm/pr71659-23ead69/ext/marlin/
VLLM_MEOW_MARLIN_PLANS=<ext/marlin/plans.json>
VLLM_MEOW_GLIMMER_FUSE=1
VLLM_MEOW_GLIMMER_MERGE=1                        # default on
VLLM_MEOW_GLIMMER_PACK=1
VLLM_MEOW_PLAN_NO_WAIT=1
VLLM_MEOW_COMPACT=1
VLLM_FAST_TEXT_EMBEDS=1
VLLM_MEOW_SHORT_HEAD=1
VLLM_MEOW_PROMPT_LOGPROB_CHUNK=128
VLLM_MEOW_KV_MARGIN_MB=640

# DFlash-2 drafting (v4 uses whole draft vocabulary; VLLM_MEOW_DRAFT_VOCAB unset)
VLLM_MEOW_DFLASH_QLEN=1
VLLM_MEOW_DFLASH_QMIN=0
VLLM_MEOW_DRAFT_ATTN=1
VLLM_MEOW_DRAFT_SHORT='{"1":[7,1.12],"2":[7,1.5],"3":[4,1.28],"4":[3,1.15],"5":[2,1.1],"6":[1,0.8],"7":[1,0.8],"8":[1,0.8]}'
VLLM_MEOW_DECODE_GRAPHS='{"16":[1,2],"10":[3],"8":[1,2,4],"6":[5],"5":[3,6],"4":[4,7,8],"3":[5],"2":[8]}'

# Agent workload: SWA turn retention/eviction, exact hits, mixed chunking, late pick, host memo
VLLM_MEOW_SWA_TURN=512
VLLM_MEOW_SWA_PARTIAL=1
VLLM_MEOW_MIX_CHUNK=2048
VLLM_MEOW_MIX_ROUNDS=3
VLLM_MEOW_MIX_ALONE=1
VLLM_MEOW_LATE_MS=50
VLLM_MEOW_TURN=steplog,lmcgate,tokmemo,hostmemo

# LMCache client switches
LMCACHE_TRACK_USAGE=false
LMCACHE_MEOW_LOCAL_SKIP=1
LMCACHE_MEOW_LOOKUP_WAIT_MS=5
LMCACHE_MEOW_CKPT_K=16

# Multimodal limits (64 images, 256-frame / 8,192-tok video, 1 GiB decode limit)
VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=1073741824
VLLM_MEOW_VIDEO_TOKENS=8192
VLLM_MEOW_VIDEO_FIT=1

# Optional per-request uncensored direction (built with vllm/pr71659-23ead69/directions/)
VLLM_MEOW_ABL_VEC=<converted/openuncensored-v.safetensors>
```

---

## Before you change these for your machine

- **Do not drop `--kv-cache-memory-bytes` when using LMCache + `expandable_segments`:** LMCache opens the KV cache over CUDA IPC, so the KV pool must lie outside PyTorch expandable segments. Adjust the byte size for your free VRAM after compiling `meow_g15.so` and checking graph memory.
- **Do not omit `--media-io-kwargs` if serving multi-image requests:** without it, vLLM sizes the encoder cache for an unlimited video (76,800 tokens) and 64-picture prompts OOM on 24 GB cards. Likewise, keep `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=1073741824` if you send >42 high-resolution images in one call (default 715 MB rejects 48 × 2720×1536 images with HTTP 400).
- **Keep `VLLM_MEOW_DECODE_GRAPHS` in step with your draft schedule:** every active `(batch, draft_count)` pair in `--speculative-config` and `VLLM_MEOW_DRAFT_SHORT` needs a captured graph; a missing shape falls into the next larger graph (~2.5 ms/step slower).
- **Keep `VLLM_MEOW_DRAFT_VOCAB` unset unless you re-check OOV on your own traffic:** the 64K pruned head saved ~0.2–0.3 ms/step in v1–v3, but 1.6–2.0% of real agent tokens fell outside it and ended 15-draft runs early; the full draft head gained +7.2% tokens/check and freed 98 MiB/card.
- **Keep a fresh LMCache L2 folder per model / layout, and keep patch 14 on with `--enable-dbo`:** never share an L2 folder across models or across an unguarded `--enable-dbo` + prefix-caching run. On Glimmer v1 without patch 14 (`VLLM_MEOW_UBATCH_GUARD`, on by default since v1.1), a request hitting blocks another request was filling in the same step read stale KV in **5 of 10 pairs**; we discarded v1's L2 store.
- **Uncensored switch requires a thinking effort:** OpenUncensored's direction cuts StrongREJECT refusals 20/20 → 3/60 at effort `low` (0.020 benign KL5), while with thinking disabled by our custom template refusals move only 57/60 → 39/60.

---

## Checked on 2026-12-20 (v4)

- **Public patch series (`apply.sh` &amp; `check-upstream.sh`, 2026-12-20):** `apply.sh` on clean upstream files applied **78 of 78** (vLLM) and **11 of 11** (LMCache) with zero fuzz; `check-upstream.sh` checked **79 of 79** (including `test-only/E112-unit-tests.patch`) and **11 of 11**.
- **Tree diff vs production:** **4,530** source files under `vllm/` compared against production's tree — **7 with other code** (E091 from the 35B base and the unpublished research code of the uncensored mode); on LMCache, 3 files differ for Qwen4-only state-group switches left off here ([vLLM details](vllm/pr71659-23ead69/README.md#how-the-series-was-made-and-checked-2026-12-20) · [LMCache details](lmcache/v0.5.6/README.md#how-the-series-was-made-and-checked-2026-12-20)).
- **Public-tree unit tests &amp; 1-GPU startup:** unit tests without a GPU passed **192 passed, 10 skipped** (plus 3 added upstream tests passed); the built `meow_g15.so` matched production's bytes in 70 cases on one RTX 3090; the patched tree started on **one** RTX 3090, text only (chat, code, tool calls, JSON schema, mixed 18-request matrix, exact prefix hits 40/40).
- **Not done on the public patched tree:** a start on **two cards**, and pictures or video on it. All two-card benchmarks and multimodal checks on this repo come from production's tree (diffed against the public tree above).
- **Production checks (2026-12-19, 2× RTX 3090):** on frozen v4 — same-step shared prefix 16/16, exact prefix tail 40/40, streamed tool calls, JSON schema (12/12), images (4/4 + four concurrent 12 × 2720×1536 requests), videos (2/2 + 256-frame long clip), LMCache restore (64/64 exact) and 8-way stress (0/6 bad), mixed 18-request matrix (0/18 bad), and worst-case multimodal peak (23,584 / 24,124 MiB with two test LMCache servers; live uses one = 276 MiB less). Single-request 64×1080p and 48×2720×1536 ran before v1 (64×1080p again on v2); 1/6-pool preemption stress matched 24,630/24,630 across four runs on frozen v2 (22,950/22,950 at 100% pool) and 7,200/7,200 on the development tree ten minutes before v4's last commit.
