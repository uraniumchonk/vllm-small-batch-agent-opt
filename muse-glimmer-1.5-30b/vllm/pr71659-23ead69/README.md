# vLLM PR #71659 at 23ead69, for Muse Glimmer 1.5 30B

Upstream: `vllm-project/vllm`, pull request #71659 at head `23ead6949b12f5ad82fad7386e4c82a3eebd7c0e`,
the same base as [our Qwen4-35B-A3B set](../../../qwen4-35b-a3b/vllm/pr71659-23ead69/README.md).
[`series`](series) applies that set first (49 patches, the same files by relative path) and then the
29 patches of this folder, 78 in all. Model support itself is patch 01, the file of vLLM PR #75696.
Rig, flags and results: [model README](../../README.md). Written for
Muse Glimmer 1.5 30B (NVFP4) with its DFlash-2 drafter on 2× RTX 3090, TP2, PCIe only; no attempt at
generality. In our production from 2026-12-19 13:33 to 2026-12-20 06:30, in the form of this folder from
20:11, and again from 2026-12-20 12:10 to 2026-12-22 01:11, together with
[LMCache 0.5.6](../../lmcache/v0.5.6/README.md).

## Apply and build

```
git clone https://github.com/vllm-project/vllm && cd vllm
git fetch origin pull/71659/head && git checkout 23ead6949b12f5ad82fad7386e4c82a3eebd7c0e
<this repo>/scripts/apply.sh <this repo>/muse-glimmer-1.5-30b/vllm/pr71659-23ead69 .
```

The launch library of patch 04 is built from the checkout's own Marlin sources (19 s on our machine):

```
cd <this repo>/muse-glimmer-1.5-30b/vllm/pr71659-23ead69/ext/marlin
python3 make_g15.py <vLLM checkout>/csrc
CUDA_HOME=<CUDA toolkit root> TORCH=<site-packages/torch> ./build.sh
```

`plans.json` beside it holds our launch plans for the 82 SMs of a 3090. On another card run
`sweep_small.py` and write your own; a shape without a plan keeps vLLM's choice.

| Folder | What it holds |
|---|---|
| [ext/marlin/](ext/marlin/) | generator, build script, plans, the check against vLLM's op, the sweep |
| [templates/](templates/) | the chat template we serve with: Meta's, with a way to turn thinking off, card A |
| [directions/](directions/) | converter for the direction file of the uncensored switch, card J |
| [test-only/](test-only/) | unit tests for a source checkout; apply.sh leaves them out |

## Patches and switches

Every switch is an environment variable of the vLLM server and off when unset, unless the list says
otherwise. "Since" is the first of our five versions of 2026-12-19 that ran the patch: v1 13:33, v1.1 14:36,
v2 17:07, v3 18:51, v4 20:11. The letters name the cards below. Written by: Claude, except patches 16
and 17 (Codex) and the model file in 01 (vLLM PR #75696 by ruanslv; our changes to it by Claude).

| Patch | Since | Card |
|---|---|---|
| [E112-01-glimmer15-model-pr75696](E112-01-glimmer15-model-pr75696.patch) | v1 | A |
| [E112-02-muse-parser-open-answer](E112-02-muse-parser-open-answer.patch) | v1 | A |
| [E112-03-parser-drop-info-once](E112-03-parser-drop-info-once.patch) | v1 | A |
| [E112-04-split-step-exchange](E112-04-split-step-exchange.patch) | v1 | B |
| [E112-05-dflash-query-length](E112-05-dflash-query-length.patch) | v1 | C |
| [E112-06-plan-no-wait](E112-06-plan-no-wait.patch) | v1 | C |
| [E112-07-block-end-fuse](E112-07-block-end-fuse.patch) | v1 | B, J |
| [E112-08-decode-round2](E112-08-decode-round2.patch) | v1 | B, C, E, F |
| [E112-09-image-settings-schema-gate](E112-09-image-settings-schema-gate.patch) | v1 | A |
| [E112-10-video-frame-times](E112-10-video-frame-times.patch) | v1 | I |
| [E112-11-video-frame-cap](E112-11-video-frame-cap.patch) | v1 | I |
| [E112-12-kv-outside-expandable](E112-12-kv-outside-expandable.patch) | v1 | E |
| [E112-13-evict-old-windows](E112-13-evict-old-windows.patch) | v1 | F |
| [E112-14-ubatch-hit-guard](E112-14-ubatch-hit-guard.patch) | v1.1 | F |
| [E112-15-partial-hits](E112-15-partial-hits.patch) | v2 | F |
| [E112-16-stream-tool-calls](E112-16-stream-tool-calls.patch) | v2 | A |
| [E112-17-tokmemo-added-tokens](E112-17-tokmemo-added-tokens.patch) | v2 | H |
| [E112-18-turn-window-after-hit](E112-18-turn-window-after-hit.patch) | v2 | F |
| [E112-19-mix-chunk](E112-19-mix-chunk.patch) | v2 | G |
| [E112-20-draft-short](E112-20-draft-short.patch) | v2 | D |
| [E112-21-mix-share-by-wait](E112-21-mix-share-by-wait.patch) | v2 | G |
| [E112-22-decode-graphs-ubatch-exit](E112-22-decode-graphs-ubatch-exit.patch) | v2 | D |
| [E112-23-mix-pictures](E112-23-mix-pictures.patch) | v2 | G |
| [E112-24-video-tokens](E112-24-video-tokens.patch) | v3 | I |
| [E112-25-whole-launches](E112-25-whole-launches.patch) | v3 | B |
| [E112-26-hostmemo](E112-26-hostmemo.patch) | v3 | H |
| [E112-27-mix-alone-late](E112-27-mix-alone-late.patch) | v4 | G |
| [E112-28-step-clock-media](E112-28-step-clock-media.patch) | v4 | G |
| [E112-29-draft-fit-per-batch](E112-29-draft-fit-per-batch.patch) | v4 | D |

All 29 are in v4. The patches with a switch, and what we set:

- **04 split-step-exchange**: `VLLM_MEOW_CE_AR=1`, `VLLM_MEOW_DBO_IPC=1`, `VLLM_MEOW_DBO_COMM_SMS=<SMs>` (4), `VLLM_MEOW_MARLIN_G15=<library>`, `VLLM_MEOW_MARLIN_PLANS=<json>`; 0 SMs held back
- **05 dflash-query-length**: `VLLM_MEOW_DFLASH_QLEN=1`, `VLLM_MEOW_DFLASH_QMIN=<positions>`; no minimum
- **06 plan-no-wait**: `VLLM_MEOW_PLAN_NO_WAIT=1`
- **07 block-end-fuse**: `VLLM_MEOW_GLIMMER_FUSE=1` (`VLLM_MEOW_GLIMMER_FUSE_AR=0` leaves the exchange out of it), `VLLM_MEOW_ABL_VEC=<file>`
- **08 decode-round2**: `VLLM_MEOW_GLIMMER_MERGE` (on by default), `VLLM_MEOW_GLIMMER_PACK=1`, `VLLM_MEOW_SHORT_HEAD=1`, `VLLM_MEOW_DRAFT_ATTN=1`, `VLLM_MEOW_DRAFT_VOCAB=<json>`, `VLLM_MEOW_COMPACT=1`, `VLLM_MEOW_PROMPT_LOGPROB_CHUNK=<rows>` (1024), `VLLM_MEOW_KV_MARGIN_MB=<MiB>`, `VLLM_MEOW_SWA_TURN=<tokens>`; `VLLM_MEOW_DRAFT_VOCAB` in v1 to v3 only
- **13 evict-old-windows**: with `VLLM_MEOW_SWA_TURN`
- **14 ubatch-hit-guard**: `VLLM_MEOW_UBATCH_GUARD` (on by default)
- **15 partial-hits**: `VLLM_MEOW_SWA_PARTIAL=1`
- **17 tokmemo-added-tokens**: part `tokmemo` of `VLLM_MEOW_TURN`
- **18 turn-window-after-hit**: with `VLLM_MEOW_SWA_TURN`
- **19 mix-chunk**: `VLLM_MEOW_MIX_CHUNK=<tokens>`, `VLLM_MEOW_MIX_ROUNDS=<steps>`
- **20 draft-short**: `VLLM_MEOW_DRAFT_SHORT=<json>`, `VLLM_MEOW_DRAFT_FIT_MIN=<fit>` (0.85)
- **21 mix-share-by-wait**: with `VLLM_MEOW_MIX_CHUNK`
- **22 decode-graphs-ubatch-exit**: `VLLM_MEOW_DECODE_GRAPHS=<json>`
- **23 mix-pictures**: with `VLLM_MEOW_MIX_CHUNK`
- **24 video-tokens**: `VLLM_MEOW_VIDEO_TOKENS=<tokens>`, `VLLM_MEOW_VIDEO_FIT=1`
- **25 whole-launches**: `VLLM_MEOW_DBO_ALIGN=<rows>`
- **26 hostmemo**: part `hostmemo` of `VLLM_MEOW_TURN`
- **27 mix-alone-late**: `VLLM_MEOW_MIX_ALONE=1`, `VLLM_MEOW_LATE_MS=<ms>`
- **28 step-clock-media**: with `VLLM_MEOW_LATE_MS`
- **29 draft-fit-per-batch**: the second value in `VLLM_MEOW_DRAFT_SHORT`

The other patches have no switch and are on when applied.

Switches of the 35B set that Glimmer uses too: `VLLM_MEOW_TP_SAMPLE_BCAST=1` (E058),
`VLLM_MEOW_IPC_AG=1` (E105k), `VLLM_FAST_TEXT_EMBEDS=1` (E046), `VLLM_MEOW_TURN` (E083) and
`VLLM_MEOW_COW_GUARD` (E106, on by default). The rest of that set acts on Qwen4's layers or stays off.

## Production settings

```
PYTORCH_ALLOC_CONF=expandable_segments:True
NCCL_P2P_DISABLE=0 NCCL_P2P_LEVEL=PXB NCCL_CUMEM_ENABLE=0
VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1
VLLM_MEOW_DBO_IPC=1 VLLM_MEOW_DBO_ALIGN=64 VLLM_MEOW_CE_AR=1 VLLM_MEOW_DBO_COMM_SMS=0
VLLM_MEOW_TP_SAMPLE_BCAST=1 VLLM_MEOW_IPC_AG=1
VLLM_MEOW_MARLIN_G15=<path>/meow_g15.so VLLM_MEOW_MARLIN_PLANS=<path>/plans.json
VLLM_MEOW_GLIMMER_FUSE=1 VLLM_MEOW_GLIMMER_PACK=1
VLLM_MEOW_PLAN_NO_WAIT=1 VLLM_MEOW_COMPACT=1 VLLM_FAST_TEXT_EMBEDS=1
VLLM_MEOW_DFLASH_QLEN=1 VLLM_MEOW_DRAFT_ATTN=1 VLLM_MEOW_SHORT_HEAD=1
VLLM_MEOW_PROMPT_LOGPROB_CHUNK=128 VLLM_MEOW_KV_MARGIN_MB=640
VLLM_MEOW_SWA_TURN=512 VLLM_MEOW_SWA_PARTIAL=1
VLLM_MEOW_MIX_CHUNK=2048 VLLM_MEOW_MIX_ROUNDS=3 VLLM_MEOW_MIX_ALONE=1 VLLM_MEOW_LATE_MS=50
VLLM_MEOW_DRAFT_SHORT='{"1":[7,1.12],"2":[7,1.5],"3":[4,1.28],"4":[3,1.15],"5":[2,1.1],"6":[1,0.8],"7":[1,0.8],"8":[1,0.8]}'
VLLM_MEOW_DECODE_GRAPHS='{"16":[1,2],"10":[3],"8":[1,2,4],"6":[5],"5":[3,6],"4":[4,7,8],"3":[5],"2":[8]}'
VLLM_MEOW_TURN=steplog,lmcgate,tokmemo,hostmemo
VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=1073741824 VLLM_MEOW_VIDEO_TOKENS=8192 VLLM_MEOW_VIDEO_FIT=1

vllm serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 --tensor-parallel-size 2 --max-model-len 262144
  --max-num-seqs 8 --max-num-batched-tokens 4096 --attention-backend FLASHINFER
  --gpu-memory-utilization 0.94 --kv-cache-memory-bytes 9648996352
  --kv-cache-dtype fp8 --kv-cache-dtype-skip-layers sliding_window
  --enable-dbo --dbo-prefill-token-threshold 513 --dbo-decode-token-threshold 1000000
  --limit-mm-per-prompt '{"image":64,"video":1}' --media-io-kwargs '{"video":{"num_frames":256,"fps":2}}'
  --reasoning-parser muse --tool-call-parser muse --enable-auto-tool-choice
  --chat-template <path>/chat_template_glimmer.jinja --default-chat-template-kwargs '{"current_date":""}'
  --speculative-config '{"method":"dflash","model":"meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant","num_speculative_tokens":15,"attention_backend":"FLASH_ATTN","draft_sample_method":"probabilistic","rejection_sample_method":"block","num_speculative_tokens_per_batch_size":[[1,2,15],[3,3,9],[4,4,7],[5,5,5],[6,6,4],[7,8,3]]}'
  --compilation-config '{"prefill_cudagraph_capture_token_sizes":[1,2,3,4,6,8,12,16,24,32,40,48,64,96,128,192,256,320,384,448,512]}'
```

The LMCache flags and variables are on [its page](../../lmcache/v0.5.6/README.md). The KV size in
bytes is for two 24 GB cards with one LMCache server on them; leave the flag out and vLLM sizes the
pool itself.

## Cards

Step times are milliseconds per decode step on 2× RTX 3090 with 3.2K-token conversations unless a
line says otherwise. Every one was measured on 2026-12-19, most of them once, on the build that held
the patches before it, so they show where the time went and do not add up to a forecast.

### A. The model, its parser and its template (01, 02, 03, 09, 16)

- **01** is the one file of vLLM PR #75696 by ruanslv, unchanged, at its head `9a768a06`. The PR was
  open and a draft on 2026-12-20; when it is merged, take the merged file and drop this patch.
- **09**: that PR takes the image processor's settings from a base class this base does not have; the
  patch brings them. It also moves the structured-output gate to `to=user`, the point where the model
  starts its answer, so a JSON schema binds the answer and leaves reasoning and tool messages free.
- **02**: our template opens the answer itself when thinking is off. The parser then treats reasoning
  as over. A last tool parameter without its closing tag keeps its value.
- **03**: the parser engine built a table over the tokenizer's 2,044 reserved tokens two or three
  times per chat request: 0.85 s on the API server's event loop. It is built once now.
- **16**: tool calls are streamed, the name first and then the arguments in pieces that are valid
  under the tool's schema. Longest silence while a 60-line file was written: 0.23 s.
- The template: Meta's reasons at `xhigh` and has no off setting. Ours takes `enable_thinking` and
  `reasoning_effort`; nothing set means off, and thinking without an effort means `high`. With tools
  and thinking off the model reasons at `low`, so that it can still call one.

### B. Two cards without NVLink (04, 07, 08, 25)

- **Split prompt steps** (04, `--enable-dbo`): a prompt step runs in two halves, and one half's
  exchange between the cards runs beside the other half's matrix products. `VLLM_MEOW_CE_AR=1` moves
  the rows with the copy engines, so the exchange takes no SM from them. Cold 60K prompt: 2,696 to
  about 3,000 tokens/s. `VLLM_MEOW_DBO_IPC=1` keeps FlashInfer's PCIe IPC all-reduce for the steps
  that are not split; stock vLLM turns it off under `--enable-dbo`.
- **Block ends** (07, `VLLM_MEOW_GLIMMER_FUSE=1`): a block ends with a partial sum on each card. One
  kernel exchanges and adds the two, applies the post norm, adds the residual and writes the next pre
  norm, for up to 32 rows. Eight requests: 21.4 to 20.7 ms.
- **One product for qkv and the output gate** (08, `VLLM_MEOW_GLIMMER_MERGE`): 20.7 to 20.1 ms.
- **8-bit exchange** (08, `VLLM_MEOW_GLIMMER_PACK=1`): int8 groups of 32 with a BF16 unit each, 53%
  of the bytes; both cards add the same two decoded halves, so they stay equal. 32 rows: 21.6 to
  15.1 µs; eight requests: 20.1 to 19.4 ms. This one changes numbers: with FP8 KV on top, against BF16
  for both, KL 0.0007 mean and 0.011 at p99 over 48,506 assistant tokens, the same first choice for
  99.38%.
- **Whole launches** (25, `VLLM_MEOW_DBO_ALIGN=64`): the 4-bit products run 64 rows at a time, so a
  step of 2,080 rows took 627 ms and one of 2,048 rows 592 ms. Steps are cut at multiples of 64.
- **Launch library** (04, `ext/marlin/`): vLLM's own Marlin kernels with launch plans for few rows.
  Up to 64 rows its results equal vLLM's op bit for bit when no plan is set (five shapes, 8, 16 and
  64 rows). At 2,048 rows they do not, because partial sums are added in another order: the largest
  difference was one BF16 step of an output between 8 and 16 (mean output 1.9). The library was not
  timed on its own in the engine.

### C. Decode steps (05, 06, 08)

| Change | Switch | Eight requests |
|---|---|---:|
| Drafter runs drafts + 1 positions, not 16 | VLLM_MEOW_DFLASH_QLEN | 29.2 → 24.1 ms |
| Attention plans without waiting for the GPU | VLLM_MEOW_PLAN_NO_WAIT | 24.1 → 21.4 ms |
| Block ends in one kernel, card B | VLLM_MEOW_GLIMMER_FUSE | 21.4 → 20.7 ms |
| qkv and gate in one product, card B | VLLM_MEOW_GLIMMER_MERGE | 20.7 → 20.1 ms |
| 8-bit exchange, card B | VLLM_MEOW_GLIMMER_PACK | 20.1 → 19.4 ms |
| Sampling rows from each card's best 64 logits | VLLM_MEOW_SHORT_HEAD | 19.4 → 18.7 ms |
| Own window attention for the drafter | VLLM_MEOW_DRAFT_ATTN | 18.7 → 18.5 ms |

- **Plans without waiting** (06): successor of E052 for several attention groups and a window. The CPU
  knows an upper bound of each request's length; every plan that can fit is kept on the GPU and one
  kernel picks by the true length. 1,080 random batches gave the same plans and outputs, bit for bit,
  as the stock path. A length outside the expected range is logged and turns the path off.
- **Short head** (08): for steps whose rows all sample with top-k 1 to 64 or at temperature 0 and that
  no logits processor, log-probability request or grammar touches. 8,291 real rows compared with the
  stock filter: none kept another token set. `VLLM_MEOW_SHORT_HEAD_CHECK=<steps>` repeats the comparison.
  It needs two cards; on one it logs that it is off.
- **Drafter attention** (08): 158 to 35 µs a layer.
- `VLLM_MEOW_DRAFT_VOCAB` on a 4-bit head (08) is not used any more: on agent text 1.6% to 2.0% of the
  tokens lay outside our list of 65,536 and cut long drafts short. The whole head gives 7% more tokens
  per step for 1% to 1.6% more time.

### D. How many drafts (20, 22, 29)

A step costs by the rows it checks: 14.2 ms for 8 rows, 14.9 to 15.7 up to 16, 17.4 to 18.7 for 17
to 32, 25.6 at 48, 32.1 at 64. So the draft count per request falls with the number of requests and
fills 16 or 32 rows, and `VLLM_MEOW_DRAFT_SHORT` names a second, shorter count for text whose drafts
fit badly. The fit is the mean of the accepted drafts among the first three, per request.

| Requests | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Drafts | 15 | 15 | 9 | 7 | 5 | 4 | 3 | 3 |
| Short count | 7 | 7 | 4 | 3 | 2 | 1 | 1 | 1 |
| used below a fit of | 1.12 | 1.5 | 1.28 | 1.15 | 1.1 | 0.8 | 0.8 | 0.8 |

Inside the same running answers, tokens per second together: two requests of code 679 with 7 drafts
and 854 with 15; three of English prose 399 with 7 and 441 with 4; eight of Chinese prose 666 with 3
and 694 with 1.

**22**: `VLLM_MEOW_DECODE_GRAPHS` lists, per query length (drafts + 1), the request counts that get a
CUDA graph; a count that is not listed pads up to the next larger graph. Our
schedule at the time needed 11 graphs in place of 24: 0.5 GiB less per card. The same patch ends the
worker 15 s after one half of a split step has failed; before, the other half waited for ever and the
server stayed up without answering.

### E. Room for the KV cache (08, 12)

- `VLLM_MEOW_COMPACT=1` lays the loaded weights side by side, `VLLM_MEOW_PROMPT_LOGPROB_CHUNK=128`
  shrinks a buffer that a 202K vocabulary makes 1.2 GiB large, `VLLM_MEOW_KV_MARGIN_MB=<MiB>` replaces
  two fixed safety margins by one you measured. Text only: 1,766,310 to 2,127,228 tokens.
- FP8 KV on the 13 global layers (vLLM's own flags): 1.34M to 1.93M tokens. The window layers stay BF16.
- Production, with pictures, video and LMCache: 1,935,149 tokens, 7.38 conversations of 262,144.
- **12**: LMCache opens the KV cache through CUDA IPC, which fails for memory in expandable segments
  ("pidfd_getfd: Operation not permitted"). The cache is allocated outside them.

### F. Prefix cache for a model with sliding windows (13, 14, 15, 18)

39 of the 52 layers and the drafter see 2,048 tokens, so a cached conversation can be resumed only
where the window before that point is still there.

- **Windows at the end of a turn** (08, 18; `VLLM_MEOW_SWA_TURN=<tokens>`): the window behind a
  finished answer stays cached, so the next turn starts at the answer's end.
- **Which windows go first** (13): every turn leaves two windows behind, and in plain LRU order about
  50 turns of other conversations pushed an idle one out of a pool that was 20% to 30% in use. Now the
  windows of turns before the last two go first. Replay of 717 recorded agent calls: 376,543 to
  212,201 tokens read again; with 64K more in every conversation 939,743 to 212,201.
- **Hits to the last equal token** (15, `VLLM_MEOW_SWA_PARTIAL=1`): hits end on every 64-token
  boundary whose window is cached, and behind the last boundary of a prompt and of its answer the
  tokens are compared one by one. The block a hit ends in is copied.
- **A wrong answer this found** (14, on by default): with `--enable-dbo` each layer runs one half of a
  step before the other. A short request that hit blocks which a longer one was filling in the same
  step could read them before they were written. On our first version 5 of 10 pairs of requests sent
  together answered from stale keys and values. A hit on such blocks waits one step now. Anyone who
  runs prefix caching with microbatches should check for this. What such a run wrote to LMCache can be
  wrong as well: we started again with an empty store. `VLLM_MEOW_UBATCH_GUARD=0` turns the guard off.

### G. Long prompts beside short turns (19, 21, 23, 27, 28)

Stock vLLM gives a running prompt the whole token budget of each step, so while one 48K prompt is read
nobody else starts. `VLLM_MEOW_MIX_CHUNK=<n>` lets all prompts together compute n tokens a step when
others are around, first the one that has waited longest for its size (21);
`VLLM_MEOW_MIX_ROUNDS=<r>` puts r steps of answers after each such step.

First token of a short turn while a 48K prompt is read, ms:

| Setting | Turns | Median | p90 | Max | The long prompt |
|---|---:|---:|---:|---:|---:|
| off | 4 | 13,744 | 15,995 | 15,995 | 16.7 s |
| chunk 2,048, 3 rounds | 13 | 523 | 747 | 772 | 18.7 s |
| chunk 1,024, 3 rounds | 15 | 289 | 454 | 458 | 21.9 s |

With the switch off only four turns fitted beside the prompt; they waited 11.5, 13.0, 14.5 and 16.0 s.

- **27**: two steps are in flight, so a request that arrives beside a prompt that was alone waited for
  two steps of 1.2 s. `VLLM_MEOW_MIX_ALONE=1` reads a lone prompt in short steps too, and
  `VLLM_MEOW_LATE_MS=50` chooses the next step 50 ms before the running one ends. With one small turn
  every 0.4 s beside a new 48K text (another script than the table above), median / p90 / max: 1,230 /
  2,620 / 3,369 ms before, 382 / 636 / 921 after. The long prompt's own first token: 15.3 to 16.0 s.
- **23**: prompts with pictures could wait for each other for ever under patch 19. Apply both.
- **28**: the step clock of 27 starts with usable times for pictures and videos.
- The price: a prompt of more than 5,000 new tokens waits longer when others are busy, 7.7 and 11.0 s
  in two runs against 5.8 s at the median in a replay of eight agents. All of their calls together
  took 8% less time.

### H. Host work of a long conversation's next turn (17, 26)

At 146K tokens about half of the time before a small turn's step was work over the whole conversation.
`VLLM_MEOW_TURN` part `tokmemo` (E083) keeps the token ids of unchanged parts; **17** lets it do so for
Glimmer's message markers. Part `hostmemo` (**26**) takes the block hashes of the longest beginning
shared with an earlier prompt from it, hands the ids on as one packed array, and compiles the server's
own chat template outside jinja2's sandbox. First token of a turn with 44 or 45 new tokens at the engine,
v2 against v3: 36.0 to 32.9 ms at 16K, 46.2 to 36.0 at 64K, 67.1 to 48.5 at 160K.

The template you serve with then runs unsandboxed: use this part with a template you trust. A template
that a request brings along stays in the sandbox.

### I. Pictures and video (10, 11, 24)

- **10**: the frame numbers and rate reach the processor. Before, a 6 s clip was labelled 0 to 15 s.
- **11**: `num_frames` of `--media-io-kwargs` is the cap for the encoder budget and for what is kept.
- **24**: `VLLM_MEOW_VIDEO_TOKENS=8192` makes up to 256 frames share one budget of vision tokens, and
  `VLLM_MEOW_VIDEO_FIT=1` takes fewer frames from a clip that would pass the decode limit. One minute
  of video with a new number every 2 s: 2 and 4 of 10 read right with 64 frames, 10 and 10 with 256.
  The encoder looks at a whole video in one step, up to 5 s for 8,192 tokens, and others wait for it.

### J. Uncensored switch (07)

Off unless `VLLM_MEOW_ABL_VEC` names a direction file; then a request turns it on for itself with
`vllm_xargs: {"meow_abl": 1}`, and both kinds run side by side in one batch. The edit is the one of
OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored (Apache-2.0): one direction per attention and MLP
output, removed before the block's post norm. Their `abliteration_edit.safetensors` (7 MB) is not
copied here; download it and run `directions/make_direction_file.py` on it. How the switch is served
as a second model name:
[two model names, one process](../../../qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#serving-the-uncensored-switch-two-model-names-one-process)
on the 35B's page.
The model's license and Meta's usage policy still apply to what you do with it.

Production runs the same mode through a larger research module that is not published. The class in
this patch reads the same 104 directions and strengths from the file, value for value.

### K. For tests

`VLLM_MEOW_TUNE=<json file>` (20) changes draft counts and step shares on a running engine, so that two
settings are compared inside the same answers. `VLLM_MEOW_CE_AR_CHECK`, `VLLM_MEOW_SHORT_HEAD_CHECK`
and `VLLM_MEOW_GLIMMER_PACK_TEST` compare a fast path with the stock one. None is set in production.

## How the series was made and checked (2026-12-20)

- The 29 production commits that touch `vllm/` were replayed on the public 35B series. Comments, patch
  ids in log lines and file paths were reworded; patch 07 carries the small direction module of card J.
- `apply.sh` on a clean checkout of the base: 78 patches, zero fuzz.
- Against the tree production runs, 4,530 source files under `vllm/`: 4,439 equal, 70 with other
  comments or docstrings, 14 with other patch ids in log lines, 7 with other code or kernel comments.
  Those 7 are E091 (in the 35B set, not in production) and the unpublished research code of the
  uncensored mode.
- Unit tests of `test-only/` on the patched tree, no GPU: the nine files listed below 192 passed, 10
  skipped; the three tests it adds to vLLM's own `test_config.py` and `test_scheduler.py` passed. Of
  all tests in `test_scheduler.py` 230 passed; the other 100 need model configs or GPUs that the test
  machine does not offer offline.
- `make_g15.py` writes the sources production's library was built from. The library built with
  `build.sh` and production's gave the same bytes in 70 cases on one RTX 3090 (five shapes, 1 to 2,048
  rows, all SMs and 78).
- The patched tree was started on **one** RTX 3090, text only, with the switches that work on one card:
  chat, code, tool calls, JSON schema, 18 kinds of requests mixed, hits to the last equal token (40 of
  40 numbers of the turn before recalled). Without the switch and with strength 0 the answers were
  equal bit for bit.
- Not done: a start of this patched tree on two cards, and pictures or video on it. Production runs
  those paths on the tree it was compared with.

## Unit tests

```
patch -p1 < <this folder>/test-only/E112-unit-tests.patch
pytest --noconftest -o addopts="" tests/v1/core/test_meow_mix.py tests/v1/core/test_meow_tails.py \
  tests/v1/core/test_meow_swa_turn.py tests/v1/core/test_meow_hash_memo.py tests/v1/engine/test_meow_late.py \
  tests/renderers/test_glimmer.py tests/parser/engine/test_muse.py tests/multimodal/test_meow_video_budget.py \
  tests/v1/worker/test_gpu_ubatch_slicing.py
```

Tests of the tokenizer, the template and the processor need a local copy of the model; they are
skipped without one.
