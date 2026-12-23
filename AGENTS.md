# AGENTS.md

Entry point for coding agents. This repo holds patches for
[vLLM](https://github.com/vllm-project/vllm) and [LMCache](https://github.com/LMCache/LMCache)
that make one machine serve a few agents fast: 1 to 8 requests at a time, long conversations, many
small turns, two GPUs without NVLink. They are made for one model at a time and come with the method
we used to make and measure them. Qwen4-35B-A3B v2.6 is in our production since 2026-12-23 07:02. Muse Glimmer 1.5 30B
ran there between 2026-12-19 and 2026-12-22 and is kept ready to switch to; the Qwen3.8-27B set stays
here with its numbers.

- It is a small, specialized project and an index, not a fork. Each patch set is made for
  one model on one rig and makes no attempt at generality. Other models, GPUs,
  quantizations or parallel sizes are untested and we do not support them. Porting to
  them is your own work: the port route below gives the method and the constants to
  re-derive.
- Our servers run at most 8 requests at once (the 27B 4), and the numbers here are for that range.
  vLLM's own defaults are 1,024 sequences at once on cards with 70 GiB or more (the A100 excepted)
  and 256 on others (`get_batch_defaults` in `vllm/engine/arg_utils.py`, PR #71659 head). With 9 to
  about 128 requests at once (a studio, a small company) the cards should not be full either, so we
  expect the same gaps there, smaller as the batch grows. We have measured nothing above 8: measure
  before you port.
- Patches are kept per model, per engine, per engine version. A patch is a `git diff`
  against the untouched files of an upstream release tag.

| Model | Folder | Engine version | Patches | Status |
|---|---|---|---|---|
| Qwen4-35B-A3B (MoE, 10 × (3 GDN + 1 QSA) layers, PLE n-gram table), W4A16 experts + PLE table (official BF16 since 2026-12-14, FP8 before), MTP (v2.4 to v2.6: 4 probabilistic drafts at 1–2 requests, 3 at 3–4, 2 from 5 up; v2 to v2.3: 4 at 1–2, 2 from 3 up; v1: 3 greedy drafts at 1–2 requests), 2× RTX 3090, TP2 | [qwen4-35b-a3b](qwen4-35b-a3b/README.md) | vLLM PR #71659 head 23ead69 | E065a, E065b; ports E006a/b/c, E043–E047, E058; E066–E075, E077, E080, E081, E083, E084; E091 (build fix, 2026-12-05; not in our production build); E059 (uncensored switch, with its direction file, 2026-12-06); v2 (2026-12-11): E100, E105a–n, E106, research tools among them off; v2.1 (2026-12-12): E106 completion, E106c, E106 head fix; v2.2 (2026-12-12): E106f, E106g (engine-exit fixes); v2.3 (2026-12-13): E106h (B4 side blocks); v2.4 (2026-12-22): E115a, E115d–g (next turn of a chat; E115b, c, h are off); v2.5 (2026-12-22): E115i–k (batch work steps aside); v2.6 (2026-12-23): E119 (card tier), E120a–d (repairs) | **in our production since 2026-12-05**, except 2026-12-19 13:33 to 12-20 06:32 and 12-20 12:09 to 12-22 01:12 (Muse Glimmer ran); v2 from 2026-12-11 09:51, v2.1 from 2026-12-12 06:18, v2.2 from 2026-12-12 10:20, v2.3 from 2026-12-13 00:28, v2.4 from 2026-12-22 14:49, v2.5 from 2026-12-22 17:55, v2.6 from 2026-12-23 07:02 (a first v2 run, 06:05–07:54, was rolled back: v1 and v2 read each other's state from one LMCache store, whose key does not carry the draft count; the store is now emptied at every switch between builds whose stored state differs) (the switches in its model README; production runs E059's mode through unpublished research code, E079) |
| | | LMCache 0.5.6 | the Qwen3.8-27B set + E041, E078, E084, E085; E093, E101 (running since before v2.3, published 2026-12-23); E115l (v2.4); E115m, E116 (v2.5); E117, E118, E120e–g, E122 (v2.6) | in our production since 2026-12-05, with the same gaps |
| Muse Glimmer 1.5 30B (dense; 39 sliding-window and 13 global attention layers), NVFP4, FP8 KV on the global layers, DFlash-2 drafter with 3 to 15 drafts by request count, 2× RTX 3090, TP2 | [muse-glimmer-1.5-30b](muse-glimmer-1.5-30b/README.md) | vLLM PR #71659 head 23ead69 | the Qwen4-35B-A3B set (49, by relative path), then E112-01 to E112-29; the model file is that of vLLM PR #75696 | in our production from 2026-12-19 13:33 to 2026-12-20 06:30, in its present form from 20:11, and again from 2026-12-20 12:10 to 2026-12-22 01:11; kept ready to switch to |
| | | LMCache 0.5.6 | the Qwen4-35B-A3B set (9, by relative path), then E112 window checkpoints and E112 sub-paged attention views | in our production from 2026-12-19 13:33 to 2026-12-20 06:30 and from 2026-12-20 12:10 to 2026-12-22 01:11 |
| Qwen3.8-27B (48 GDN + 16 attention layers), AWQ-INT4, DFlash2 drafter, 2× RTX 3090, TP2 | [qwen3.8-27b](qwen3.8-27b/README.md) | vLLM 0.33.0 | v1: E003, E005, E006a/b/c, E031; v2 adds E042–E047, E052, E053; E058; E059 (uncensored switch, with its direction file) | in our production from 2026-11-04 to 2026-12-05 (E031 from 2026-11-13, v2 from 2026-11-28, E058 and E059 from 2026-11-29) |
| | | LMCache 0.5.6 | E014, E030, E033, E034, E062 (+ kv_probe, test only) | in our production from 2026-11-04 to 2026-12-05, with vLLM 0.33.0 (E030 and E033 from 2026-11-13, E034 from 2026-11-14, E062 from 2026-12-02) |
| | | vLLM 0.28.0 | E003 | A/B tested 2026-11-03; superseded by 0.33.0 |

What the Muse Glimmer 1.5 set did on our rig (2026-12-19; details in
[results](muse-glimmer-1.5-30b/results/README.md)): decode step at 1/4/8 requests with 3.2K tokens of
context 20.5 / 25.4 / 29.2 ms on the first two-card set-up (the 35B set and patches 01 to 04) →
15.4 / 18.4 / 18.5 ms with the kernels of v4. Support for the model is
patch 01 itself; no number without patches was taken. First token of short turns while a 48K-token
prompt is read: 11.5 to 16.0 s with vLLM's scheduling (4 turns) → 0.52 s median, 0.77 s at most
(13 turns; patches 19 and 21). First token of a turn with 44 or 45 new tokens, one request, through
our gateway: 40 / 51 / 76 ms at about 15K / 60K / 149K tokens of context (median of 8). KV pool 1,935,149 tokens at a 262,144-token context limit. On the
six-type suite at one request it was faster than the 35B on numeric text (981.7 against 649.4 tok/s)
and slower on the other five (prose 109.2 against 257.0); those runs are eight days apart.

What the Qwen3.8-27B set did on our rig (one request, greedy; details in
[results](qwen3.8-27b/results/README.md)): decode step 25.11–26.03 ms on unpatched vLLM
0.33.0 → 18.25–18.29 ms with patch set v1 → 15.81–15.84 ms with patch set v2. Those three
ranges are the min–max of `step_ms_wall` on 2026-11-28 (Ryzen 9 5900X, GPU power limit
300 W, the hardware since 2026-11-17). The median of the same six unpatched
runs is 25.42 ms; v2's is 15.83 ms. Before 2026-11-17 (Ryzen 5 5600, 250 W) the
unpatched engine read 27.10–27.47 ms and E003, E005 and E006a/b/c 19.74–19.91 ms. KV pool
393,229 → 466,666 tokens (start-log readings; 486,666 with v1), LMCache L2 bytes −43%
with E014; prefix hits on a 64-token grid with E031 (agent turns with a fixed system
prompt and tools, 29.5K tokens: TTFT p50 796 → 230 ms). Whole-stack benchmark tables live in
[vllm-small-batch-agent-notes](https://github.com/uraniumchonk/vllm-small-batch-agent-notes).

What the Qwen4-35B-A3B set did on the same rig (2026-12-05, aggregate tok/s at 1/2/4/8
requests, one run per level; details in [results](qwen4-35b-a3b/results/README.md)): 125.1 /
222.3 / 387.1 / 630.7 on the unpatched PR tree with MTP off, 173.1 / 293.1 / 523.7 / 779.4 with
the third-party settings for a pair without NVLink, 282.0 / 457.8 / 741.4 / 1,130.3 with our
vLLM and LMCache sets; decode step at one request 7.49 ms with MTP 2; KV pool 597,328 tokens at a
262,144-token context limit. v2 against v1 (2026-12-11, one window, one run): sampled replay of our traffic at 1 request
387.9 vs 339.7 decode tok/s (+14.2%), step 8.24 vs 8.56 ms; temperature-0 sweep at 1/2/4/8
340.1 / 481.0 / 817.5 / 1,171.2 vs 322.3 / 488.5 / 781.1 / 1,171.2 (undersells v2, E105g card);
KV pool 561,182 tokens (v1 584,403). v2.1 against v2 (2026-12-12, one session, sampled replay of
81 requests): 408.2 vs 399.4 decode tok/s at 1 request (+2.2%, 95% interval −0.4% to +4.9%,
includes zero), step 8.068 vs 8.110 ms; per stream at 4 requests 225.8 vs 217.5 (+3.8%,
+1.6% to +6.1%); 0 errors in 81 requests per pass. v2.2 (2026-12-12 10:20 to 2026-12-13 00:27) is v2.1
plus two engine-exit fixes; v2.3 (from 2026-12-13 00:28) is v2.2 plus E106h, with which a
request that computes its prompt holds about its prompt's KV blocks plus a fixed number instead of
about twice. Neither was timed; KV pool 562,153 tokens at the start of each.

v2.4 to v2.6 (2026-12-22 and 12-23) are about agents beside batch work. An agent with 127K to 159K
tokens of context, coming back 1 to 28 s after each answer beside seven batch conversations, had the
first token of its next turn after 940 ms on v2.5, 665 ms on v2.6 with the card tier off and 359 ms on
v2.6 (median of 22 turns, one run each); batch work wrote 466 / 465 / 444 tok/s. While an agent
writes, batch work nearly stops: three batch answers together 757 → 27 tok/s, the agent's own answer
230 → 392 (means of two runs, 2026-12-22). v2.4 against v2.3: first token of 24 real turns 403 → 201
ms in the median, 24 of 24 faster. KV pool 551,473 tokens. These versions need two fields in the
requests: [what a request has to say](qwen4-35b-a3b/README.md#what-a-request-has-to-say).

## Guardrails

Follow these on every route.

1. Brief your human first. Before you change anything, tell the person you work for in a
   few plain lines: what this repo is and the one setup it was made for, how their
   setup compares, which route you plan and why, what you will touch, what to back up
   first (guardrail 2), and what you need from them (GPU time, permission to stop a
   server). Ask which route they want when their request does not say. Start after they
   agree. Example:

   > This repo has vLLM and LMCache patches made for one setup: Qwen3.8-27B with a
   > DFlash2 drafter on 2× RTX 3090. On 2026-11-28 (Ryzen 9 5900X, 300 W) the one-request
   > greedy decode step went from 25.11–26.03 ms unpatched to 15.81–15.84 ms with patch
   > set v2. Before 2026-11-17 (Ryzen 5 5600, 250 W) the earlier patch set read
   > 27.1–27.5 ms to 19.7–19.9 ms. You run Qwen3.8-27B on one RTX 4090, so the patches
   > will not apply as is. I plan the port route: inventory your setup, decide per patch, and measure your
   > baseline. I will work in a separate venv and leave your running server alone. I need
   > about an hour of GPU time with the server stopped. Go ahead?

2. Work on a copy. Apply patches to a separate venv or a copy of `site-packages`, never to
   the `site-packages` a running production server imports. Move a patch set to
   production only after its numeric check passes, with a backup and a rollback path.
   Before that move, tell your human what a full snapshot covers and let them decide
   whether to take one: the whole venv (a self-built LMCache included), the start command
   and environment variables, and the driver and kernel state. `pre-patch-backup.tgz`
   from apply-patch-set holds only the files the series touches.
3. Stop and report on CONFLICT. Leave the `.patch` files and the target files as they
   are. A raised fuzz factor or a hand edit that forces a patch in is not a fix. Porting
   to another engine version is a new version folder, made with the optimization-method
   skill.
4. Report "not checked" when `check-upstream.sh` cannot reach GitHub. Only a run whose
   every line reads OK counts as checked.
5. Keep patch ids and measured numbers as written. A correction is a new dated line next
   to the old number; an id is never reused.
6. Ask the operator before stopping, restarting or reconfiguring a production server.
7. End with a report:
   - the version folder, its upstream tag, and the installed versions;
   - the `apply.sh --check` output, and the `check-upstream.sh` result or "not checked";
   - per patch, the start-log line found, or "missing";
   - the numeric check per class: step-time range with n, greedy outputs identical k/N,
     KL with its noise floor and token counts, `kv_probe` digests equal k/N;
   - every environment variable and flag you set, and how to undo each.

## Routes

Pick one route, load its skill, and follow it.

| You want to | Load | Then read |
|---|---|---|
| Apply a patch set to an installed engine or a source checkout, our model and rig | [skills/apply-patch-set](skills/apply-patch-set/SKILL.md) | the model README, the version folder's cards |
| Port the approach to your own GPUs, model, drafter or quantization | [skills/port-to-your-hardware](skills/port-to-your-hardware/SKILL.md) | its derive-constants reference, the cards' "Keep when porting" lines |
| Research a new model or engine version the way we did | [skills/optimization-method](skills/optimization-method/SKILL.md) | [skills/measurement](skills/measurement/SKILL.md), [skills/engine-internals](skills/engine-internals/SKILL.md) |
| Answer a question about this stack | [Answering questions](#answering-questions) below | the file its table names |

Read order for any route:

1. This file.
2. The model README: [muse-glimmer-1.5-30b/README.md](muse-glimmer-1.5-30b/README.md),
   [qwen4-35b-a3b/README.md](qwen4-35b-a3b/README.md) or
   [qwen3.8-27b/README.md](qwen3.8-27b/README.md) (scope, rig, flags, patch summary, last check).
3. The version folder's cards: for Muse Glimmer
   [vllm/pr71659-23ead69](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md) and
   [lmcache/v0.5.6](muse-glimmer-1.5-30b/lmcache/v0.5.6/README.md); for the 27B [vllm/v0.33.0](qwen3.8-27b/vllm/v0.33.0/README.md),
   [vllm/v0.28.0](qwen3.8-27b/vllm/v0.28.0/README.md),
   [lmcache/v0.5.6](qwen3.8-27b/lmcache/v0.5.6/README.md); for the 35B
   [vllm/pr71659-23ead69](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md) and
   [lmcache/v0.5.6](qwen4-35b-a3b/lmcache/v0.5.6/README.md).
4. The route's skill, then the references it names.
5. Before you compare any number with ours: [skills/measurement](skills/measurement/SKILL.md)
   and the model's results page ([muse-glimmer-1.5-30b](muse-glimmer-1.5-30b/results/README.md),
   [qwen3.8-27b](qwen3.8-27b/results/README.md),
   [qwen4-35b-a3b](qwen4-35b-a3b/results/README.md)).

## Answering questions

This stack was studied down to each kernel and the GPU feature it runs on: tensor-core
modes, fp8 support, tile shapes, PCIe peer access, what torch.compile freezes at trace
time. At that depth, general knowledge about vLLM or GPUs is often wrong for this setup,
and a wrong answer sounds as sure as a right one. Answer from the repo:

1. Find the fact in the file the table below names, and read the run it cites.
2. Quote what was measured with its experiment id, setup, engine version and date.
   Label an estimate "estimate, not measured" and give its arithmetic.
3. When the repo has no measurement for the question, say "not measured here" and name
   the measurement that would answer it ([measurement](skills/measurement/SKILL.md)). A
   different GPU, model, quantization or engine version counts as not measured.
4. Check claims about code against the source of the installed version.

| Question | Read |
|---|---|
| Where does a decode step's time go? | [results/step-anatomy.md](qwen3.8-27b/results/step-anatomy.md) |
| Was X tried, and what happened? | [results/README.md](qwen3.8-27b/results/README.md), dead ends included |
| Why does a patch exist, and what must stay when porting it? | the patch's card in its version folder |
| Does a patch transfer to my GPU or model? | [port skill](skills/port-to-your-hardware/SKILL.md) §2, [05-ampere-sm86](skills/engine-internals/references/05-ampere-sm86.md) |
| What does this layer, flag or backend do here? | [engine-internals](skills/engine-internals/SKILL.md) index, then its reference |
| Is my number comparable to yours? | [measurement](skills/measurement/SKILL.md) rules, [traps](skills/measurement/references/traps.md) |
| Can my GPUs do peer-to-peer without NVLink, and what is it worth? | [hardware/pcie-p2p.md](hardware/pcie-p2p.md) |
| Why does a short request wait for seconds while somebody's long prompt is read? | [Glimmer card G](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#g-long-prompts-beside-short-turns-19-21-23-27-28) |
| Why is an idle conversation gone from the prefix cache, and are prefix hits safe with `--enable-dbo`? | [Glimmer card F](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#f-prefix-cache-for-a-model-with-sliding-windows-13-14-15-18) |
| How do I serve agents and batch work from one engine, and what do the requests have to carry? | [what a request has to say](qwen4-35b-a3b/README.md#what-a-request-has-to-say), [results](qwen4-35b-a3b/results/README.md#agents-beside-batch-work-v24-to-v26-2026-12-22) |
| How many drafts for how many requests? | [Glimmer card D](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#d-how-many-drafts-20-22-29) |
| What can be saved on the exchange between two cards? | [Glimmer card B](muse-glimmer-1.5-30b/vllm/pr71659-23ead69/README.md#b-two-cards-without-nvlink-04-07-08-25), [07-multi-gpu-communication](skills/engine-internals/references/07-multi-gpu-communication.md) |
| How do I serve a normal and an uncensored model name from one process? | the E059 cards ([27B](qwen3.8-27b/vllm/v0.33.0/README.md#e059-per-request-refusal-direction-removal-uncensored-mode), [35B](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#e059-per-request-refusal-direction-removal-uncensored-mode-redone-for-qwen4)) and [Serving the uncensored switch](qwen4-35b-a3b/vllm/pr71659-23ead69/README.md#serving-the-uncensored-switch-two-model-names-one-process) |

**Assume you do not know.** Treat your own knowledge of kernels and GPU features as
unverified for this stack. When the repo does not settle a question, tell your human you
have not verified it. Quantization is the most common trap: a scheme's name says how
weights and activations are stored, not what the tensor cores compute.

- W4A16 and W8A16 (int4 or int8 weights, 16-bit activations): the kernel unpacks the
  weights in registers and multiplies in bf16/fp16, so int8 tensor cores stay idle; the
  gain is memory bandwidth. vLLM 0.33's Marlin takes 4-bit and 8-bit weights from SM75 up
  (`query_marlin_supported_quant_types` in `marlin_utils.py`); our W4A16 runs on Marlin
  (E022).
- W8A8 int8: activations are quantized to int8 as well, and vLLM 0.33 routes the layer to
  cutlass int8 `scaled_mm`, which uses int8 tensor cores on Ampere (code read, not
  measured here).
- W8A8 fp8 below SM89, such as a 3090: vLLM 0.33 logs "Your GPU does not have native
  support for FP8 computation ... Weight-only FP8 compression will be used leveraging the
  Marlin kernel" (`marlin_utils_fp8.py`) and runs fp8 weights with 16-bit math.
- int8 vs fp8 activations: which loses more accuracy depends on the model and its
  calibration; we have not measured it on this model.
- fp8 KV cache on sm86 is a storage format; the math stays 16-bit (E003).
- Evidence of the path that ran is the start-log kernel line or warning and the kernel
  names in an nsys trace. A scheme name, a config field or a model card shows the storage
  format only.

Answers that memory gets wrong on this stack, all measured:

- "Triton can use fp8 KV on a 3090." Triton 3.7.1 could not compile fp8e4nv loads or
  stores on sm86; E003 decodes the bytes in software.
- "A faster kernel makes the step faster." E006a's kernel passed its unit test, yet
  torch.compile fixed the branch at trace time and the compiled graph never called it
  (E008); E006c moved the branch into a custom op.
- "nsys shows where the time goes." Node-level tracing stretched a step from 27.6 to
  35.7 ms (vLLM 0.28.0) and the graph launch call from 58 to 954 µs (vLLM 0.33.0).
- "Without NVLink, GeForce cards have no P2P, so turn custom all-reduce off." Our RTX 3090s
  have no NVLink bridge and run P2P at about 26 GB/s per direction through a PCIe switch, with
  NVIDIA's open kernel modules plus the GeForce P2P patch. On Qwen4-35B-A3B, PCIe IPC
  all-reduce ran 10–15% above P2P off at 1 request (2026-12-04). The reverse also happened:
  memory-modded RTX 3080 20GB cards with a 256 MiB BAR1 reported peer access, then copied zeros or
  hung NCCL. Check `nvidia-smi topo -p2p r` and BAR1 first; [hardware/pcie-p2p.md](hardware/pcie-p2p.md).
- "Custom all-reduce runs on four GPUs." vLLM disables it on more than two PCIe-only GPUs.
- "Speculative decoding always helps." Four prose streams on vLLM 0.33.0 ran 168.5 tok/s
  with DFlash2 and 240.8 tok/s without (E006).
- "Greedy decoding on one server repeats bit for bit." On Qwen4-35B-A3B the same request sent
  alone three times matched in 0 of 560 prompt positions (KL(top-5) mean 6.1e-2); the upstream
  Marlin MoE alignment orders routes with an atomic counter. E069's test switch makes repeats
  identical at an 18–23% speed cost.
- "A crash that shows up only under concurrent load is a GPU timing problem." `AssertionError:
  Chained block copies` on Qwen4-35B-A3B (2026-12-11) did not come back when step timing was
  perturbed (0 of 5 runs); a CPU replay of the real scheduler found the trigger in the arrival
  pattern (two requests with a shared cached prefix ending inside a block in one schedule call).
  E106 card; upstream fixed the same race in vLLM #69899.

- "Prefix caching and microbatches work together." With `--enable-dbo` every layer runs one half of a
  step before the other, so a request can hit blocks that a request of the other half has yet to
  write. On Muse Glimmer 1.5 (2026-12-19) 5 of 10 pairs of requests sent together answered from stale
  keys and values, without an error; patch 14 makes such a hit wait one step.
- "An idle conversation stays cached until the pool is full." With sliding-window layers every finished
  turn leaves window blocks behind; in plain LRU order those of about 50 turns pushed an idle
  conversation out of a pool that was 20% to 30% in use (patch 13).
- "A step's time grows evenly with its tokens." The 4-bit products run 64 rows at a time: 2,080 rows
  took 627 ms, 2,048 rows 592 ms (patch 25).
- "A good drafter should draft as much as it can." Inside the same running answers two requests of code
  ran at 854 tok/s with 15 drafts and 679 with 7; three of English prose at 441 with 4 and 399 with 7
  (2026-12-19, patches 20 and 29).
- "`--scheduling-policy priority` is enough to put agents before batch work." It orders the requests
  that wait. Beside six running batch answers an agent's answer still ran at 161 tok/s; with batch
  work held to a tenth of the time (E115j) it ran at 371 (2026-12-22). On this base the flag alone can also
  leave blocks in the prefix cache that nobody computed (upstream #73405; three of its test cases fail
  here): set `VLLM_MEOW_ROOM=1` with it (E115k). And vLLM's `X-Vllm-Priority` header wins over the
  `priority` field: drop a caller's own.
- "A cache server that answers again is safe." LMCache 0.5.6 finishes the copies the engine has given
  up. After a pause of 99 s all 59 objects it still wrote held another prompt's state, without an
  error (2026-12-22, small test engine; repaired by E117).

## Repo map

```
AGENTS.md                               this file
README.md                               short landing page for people
hardware/pcie-p2p.md                    PCIe P2P on GeForce without NVLink: switch, patched open driver, gains, traps
LICENSE                                 Apache-2.0
scripts/apply.sh                        apply one version folder to a tree (zero fuzz, scratch copy first)
scripts/check-upstream.sh               apply one version folder to the upstream tag's files (needs curl)
<model>/README.md                       scope, test rig and flags, patch index, date of the last check
<model>/<engine>/v<X.Y.Z>/UPSTREAM      repo= and tag= of the upstream release
<model>/<engine>/pr<N>-<sha7>/          same layout for an unreleased pull-request head; tag= holds the full commit id
<model>/<engine>/v<X.Y.Z>/series        patch file names in apply order (# starts a comment); a name may be a relative path into another model's folder of the same engine version
<model>/<engine>/v<X.Y.Z>/*.patch       git diffs against the untouched upstream files of that tag
<model>/<engine>/v<X.Y.Z>/README.md     one card per patch
<model>/<engine>/v<X.Y.Z>/ext/          sources built beside the series, not applied by apply.sh (v0.33.0: ext/meow_wc/ for E053, since 2026-11-28; the 35B's pr71659-23ead69: ext/meow_gdn_split/ for E105f, since 2026-12-11; Muse Glimmer's: ext/marlin/ for patch 04, since 2026-12-20)
<model>/<engine>/v<X.Y.Z>/directions/   direction files that E059 loads (VLLM_MEOW_ABL_VEC), with the 27B's extraction script (2026-12-06); Muse Glimmer's holds a converter and no file
<model>/<engine>/<version>/templates/   the chat template we serve with (Muse Glimmer)
<model>/<engine>/v<X.Y.Z>/THIRD-PARTY-LICENSES  source and license of third-party code and files in that folder
<model>/<engine>/v<X.Y.Z>/test-only/    patches used only for testing, not in series
<model>/results/README.md               every experiment: question, outcome, deciding numbers
<model>/results/step-anatomy.md         where one decode step's time goes
skills/<name>/SKILL.md                  agent skills (frontmatter name + description: when to load)
skills/<name>/references/               details a skill points to
skills/measurement/scripts/             step_probe.py, logit_diff.py, typev2_bench.py, example prompt files
```

Patch ids (E003, E014, ...) are our experiment numbers, unique across the repo. A patch
keeps its id when ported to a newer engine version; letters split one experiment into
several patches (E006a/b/c). The results page uses the same ids.

## Apply and check

Paths inside the patches are relative to the package root (`a/vllm/...`,
`a/lmcache/...`). That root is the top of a source checkout at the tag in `UPSTREAM`, and
also the `site-packages` directory of the installed PyPI wheel.

```bash
scripts/apply.sh muse-glimmer-1.5-30b/vllm/pr71659-23ead69 /path/to/checkout --check  # a checkout of PR head 23ead69
scripts/apply.sh qwen3.8-27b/vllm/v0.33.0 /path/to/site-packages --check   # CLEAN / APPLIED / CONFLICT
scripts/apply.sh qwen3.8-27b/vllm/v0.33.0 /path/to/site-packages           # apply the whole series
scripts/check-upstream.sh qwen3.8-27b/vllm/v0.33.0                          # every line must read OK
scripts/apply.sh qwen4-35b-a3b/vllm/pr71659-23ead69 /path/to/checkout --check  # a checkout of PR head 23ead69
```

- `apply.sh` needs GNU patch. It tries the whole series on a scratch copy of the touched
  files first, because later patches build on earlier ones (E006c edits lines E006a
  adds). CLEAN: the series applies in order, and apply mode then patches the tree.
  APPLIED: the tree already holds the whole series. CONFLICT: the first failing patch is
  named and the tree is unchanged; stop and report (guardrail 3).
- After applying, set the switches from the model README's patch table and confirm each
  patch from the log line its card names. Steps, backup and rollback:
  [skills/apply-patch-set](skills/apply-patch-set/SKILL.md).
- With a switch unset, E003, E005 and E014 run upstream code, except that E014 still runs
  role detection at connector start ([card](qwen3.8-27b/lmcache/v0.5.6/README.md)).
  E006a/b/c are on when applied; `VLLM_E006_SMALL_M=0` turns E006a/c off.
  2026-11-28: the same holds for E031, E033, E034, E042–E047, E052 and E053 (unset means
  the upstream path). The vLLM 0.33.0 series is 14 lines. Patch set v2 also sets
  upstream's `VLLM_GDN_DECODE_KERNEL=triton`. The switch list is the model README's
  patch table. E062 (2026-12-02) has no switch: it backports upstream LMCache #5938.
  E059 (2026-12-06, both vLLM folders): with `VLLM_MEOW_ABL_VEC` unset no module is built and
  the upstream path runs; with it set, requests without `vllm_xargs {"meow_abl": a}` run at a = 0
  (bit-identical rows) and every step pays the hooks' cost (card).
  2026-12-11, 35B v2 patches: unset means the upstream path for E100 and E105b–n; E105a changes
  the DFlash2 probabilistic draft path; E106 is on by default (`VLLM_MEOW_COW_GUARD=0` turns it
  off).
  2026-12-12, 35B v2.1 patches 44–46: E106c is on by default on sm_86 GPUs (`VLLM_MEOW_QSA_SM86=0`
  turns it off); the E106 head fix runs only with `VLLM_MEOW_HEAD_FIX` set to a fitted file of your
  own (ours is not published; card).
  2026-12-12, 35B v2.2 patches 47–48: E106f is on by default (`VLLM_MEOW_QSA_WS_GUARD=0` turns it
  off) and acts only when a QSA prefill logits budget does not fit; E106g has no switch of its own
  and runs when `VLLM_MEOW_TURN` contains `inblock` (on patches up to 46, apply patch 48 or leave
  `inblock` out).
  2026-12-13, 35B v2.3 patch 49: E106h's `VLLM_MEOW_KV_B4_K=<k>` and `VLLM_MEOW_KV_B4_FREE=1` are
  unset by default (unset = patch 48's behaviour) and act only with E084's `VLLM_MEOW_KV_B4=1`; set
  `VLLM_MEOW_KV_B4_K` to the connector's `LMCACHE_MEOW_CKPT_K`. `VLLM_MEOW_KV_B4_FREE=1` stays off
  (it logs why) unless the connector pins the blocks its store ops read; since 2026-12-23 this repo's
  LMCache series does that with `LMCACHE_MEOW_OFFER_PIN=1` (E093). `VLLM_MEOW_GDN_SPLIT=1` (E105f) needs `_meow_gdn_split.so` built from
  `qwen4-35b-a3b/vllm/pr71659-23ead69/ext/meow_gdn_split/` first; `VLLM_MEOW_DRAFT_VOCAB`
  (E105c) needs your own token list.
  2026-12-23, 35B v2.4 to v2.6, vLLM patches 50–65: off until their switch is set are E115a
  (`VLLM_MEOW_LATE_MS=20`), E115d (part `hostmemo` of `VLLM_MEOW_TURN`; `1` means every part), E115e
  (`VLLM_MEOW_LMCGATE_AHEAD=4`), E115g (`VLLM_MEOW_KV_ANSWER=1`), E115j (`VLLM_MEOW_ASIDE=0.1`), E115k
  (`VLLM_MEOW_ROOM=1`) and E119 (`VLLM_MEOW_CARD_TIER=15`). E115k and E119 need
  `--scheduling-policy priority` (never set it without `VLLM_MEOW_ROOM=1`), and E115j, E115k and E119
  act on requests with a priority above 0. E115b, E115c and E115h stay off. E115f, E115i and E120a–d are
  repairs without a switch. LMCache patches 10–20: E093 and E101 are switched in the vLLM process
  (`LMCACHE_MEOW_OFFER_PIN=1`, `LMCACHE_MEOW_HIT_OFFER=1`), E116 and E118 in the server
  (`LMCACHE_MEOW_TIER=1` with `LMCACHE_MEOW_TIER_RESERVE_GB=150`, `LMCACHE_MEOW_TIER_L1_GB=8`). These two
  act only where the disk adapter's `eviction` and `--eviction-policy` say LRU (command on the LMCache
  page); the others have no switch.
  2026-12-20, Muse Glimmer 1.5 (E112-01 to E112-29): 01 to 03, 09 to 12 and 16 have no switch. 14 is
  on by default (`VLLM_MEOW_UBATCH_GUARD=0` turns it off), and so is one part of 08
  (`VLLM_MEOW_GLIMMER_MERGE=0`). 13 and 18 act with `VLLM_MEOW_SWA_TURN`, 21 and 23 with
  `VLLM_MEOW_MIX_CHUNK`, 28 with `VLLM_MEOW_LATE_MS`, 29 inside `VLLM_MEOW_DRAFT_SHORT`; 17 and 26
  are parts of `VLLM_MEOW_TURN`. The others are off until their switch is set (table in its version
  README).

## How patches are checked

- 2026-12-05, Qwen4-35B-A3B: the vLLM series (25 patches; 26 with E091, added the same evening,
  `check-upstream.sh` 26/26) applies with zero fuzz to PR #71659 head 23ead69 and the LMCache series (9 patches, 5 of them the 27B set) to v0.5.6
  (`check-upstream.sh` all OK); the patched files equal our candidate trees apart from one
  experiment then unpublished (E059) and comment-only rewrites (version pages).
- 2026-12-06: E059, the uncensored switch, added to both vLLM series (Qwen3.8-27B 16 patches,
  `check-upstream.sh` 16/16; Qwen4-35B-A3B 27 patches, 27/27). The 35B series now equals our
  candidate tree in all 61 files, E059 included, apart from comment-only rewrites. Our 35B
  production tree also carries research code we do not publish (E079: direction files with
  several candidate sets, activation capture, norm-preserving and rank-k projection rows); its
  options were off in every number we publish. On this MoE model the
  quality reference is a rerun floor measured with the same tool (results page, noise section):
  chat KL(top-5) between two server starts was 0.014–0.026, far above the 27B levels below.
- 2026-12-11: the 35B v2 patches (E100, E105a–n, E106) added as patches 28–43
  (`check-upstream.sh` 43/43). They change the 27-patch tree exactly as our v2 production
  commits changed our 2026-12-05 production tree, apart from comment and log-line rewrites and
  six lines where v2 code read the unpublished E079 code (model README, "Checked on
  2026-12-11"). Research tools on that branch are published with their switches off. The v2
  levers are lossless by construction; each card names its exactness check.
- 2026-12-12: the 35B v2.1 patches (E106 completion, E106c, E106 head fix) added as patches 44–46
  (`apply.sh --check` CLEAN 46/46, `check-upstream.sh` 46/46). They change the 43-patch tree
  exactly as our three v2.1 production commits changed our v2 production tree, apart from 4
  rewritten comment lines. Not lossless in the same sense: E106c's tile table sums in another
  order than the default table, so outputs are not bit-identical to v2 (its card); the head fix
  changes draft rows only, under rejection sampling.
- 2026-12-12: the 35B v2.2 patches (E106f, E106g) added as patches 47–48 (`apply.sh --check`
  CLEAN 48/48, `check-upstream.sh` 48/48). They change the 46-patch tree exactly as our three
  v2.2 production commits changed our v2.1 production tree, apart from 1 rewritten comment line.
  E106f's normal path is unchanged; E106g gives such a chunk one token, and the rest of that
  prefill runs without a checkpoint, as upstream runs it (cards).
- 2026-12-13: the 35B v2.3 patch (E106h) added as patch 49 (`apply.sh --check` CLEAN 49/49,
  `check-upstream.sh` 49/49). It changes the 48-patch tree exactly as our v2.3 production commit
  changed our v2.2 production tree. With its switches unset nothing changes; with them set the
  CPU arms had the same chunks, store ops, stored state positions and restored tokens per request
  (100 PASS, 0 FAIL; card).
- 2026-12-20: the Muse Glimmer 1.5 series: vLLM 78 patches (the 35B's 49, then 29), LMCache 11 (9,
  then 2). `apply.sh` on clean upstream files 78 of 78 and 11 of 11, `check-upstream.sh` all OK.
  Against the tree production runs, 4,530 source files: 7 with other code or kernel comments (E091 and
  the unpublished research code of the uncensored mode), the rest equal apart from comments and patch
  ids in log lines. Unit tests without a GPU 192 passed, 10 skipped; the patched tree answered on
  one RTX 3090, text only. It was not started on two cards (version README, "How the series was made").
- 2026-12-20, 06:32: production went back to Qwen4-35B-A3B v2.3. No patch changed.
- 2026-12-20, 12:09 to 2026-12-22, 01:12: production ran Muse Glimmer 1.5 v4 again, then
  Qwen4-35B-A3B v2.3. No patch changed.
- 2026-12-23: the 35B patches of v2.4 to v2.6 added: vLLM 50–65 (`check-upstream.sh` 65/65), LMCache 10–20
  (20/20). E093 and E101 among the latter ran in production since before v2.3. How the patched trees
  compare with production's is on the version pages. The kept states of E115g were bit for
  bit equal to the ones they replace in two test sessions; for the other patches the card names the
  check. No NLL or KL run was made for these versions.
- Every series applies with zero fuzz to its upstream tag (`check-upstream.sh`). The
  model README gives the date of the last check and whether the patched files equal the
  ones our production engine runs. Checked 2026-11-07: vLLM 0.33.0 wheel, 7 files;
  LMCache 0.5.6, 2 files. Checked 2026-11-28: the vLLM 0.33.0 series is 14 patches and
  matches production on 23 files. `ext/meow_wc/` reproduces the three sources the
  production library was built from; a library rebuilt from those sources loads, its
  sha256 differs from the production library, and it was not run on a GPU.
- Drafter-only and KV-layout changes: greedy outputs compared with the unpatched engine,
  reported as k/N identical, with acceptance listed separately.
- Changes to the target model's math (kernels, all-reduce): decode-logit KL over the
  top-20 tokens against the unpatched path, written next to two reference levels measured
  on vLLM 0.33.0 (2026-11-04): 1.72e-4 (same build, one extra concurrent request, 1,363
  tokens) and 4.48e-4 (same code path, other tree, fresh compile cache; one pair, 505
  tokens). The patches we adopted measured 4.11e-4 to 4.64e-4: 2.4–2.7× the first level
  and about equal to the second. We do not expect bit-identical tokens across builds or
  kernels. 2026-11-28: that band is the 2026-11-04 adopted set. Patch set v2 against v1
  was KL 4.71e-4 over 1,125 tokens on the test instance (top-1 agreement 99.56%) and
  KL 4.42e-4 over 915 tokens on the live server (99.45%). E045, E046 and E052 were
  bitwise identical on their own checks (KL 0).
- Engine upgrade from vLLM 0.28.0 to 0.33.0: no KL was recorded; greedy text was 2/6
  identical (E004). The 0.28.0 stack has typev2 speed runs and a corruption soak (360/360
  agent turns clean with LMCache retrieve on, 2026-08-28) in the notes repo. We found no
  output-quality comparison between the two versions (checked 2026-11-09).
- KV cache store changes: GPU checksums of every chunk on store and retrieve, zero
  mismatches (for LMCache: `qwen3.8-27b/lmcache/v0.5.6/test-only/kv_probe.patch`).
- A speed number without its correctness check does not make a patch adopted.

Tools and the eight measurement rules: [skills/measurement](skills/measurement/SKILL.md).

## Adding a model or an engine version

1. A new model gets `<model>/README.md` with its scope and test rig (copy the layout of
   [qwen3.8-27b/README.md](qwen3.8-27b/README.md)) and a row in the model table of this
   file.
2. A new engine version gets `<model>/<engine>/v<X.Y.Z>/` with `UPSTREAM`, `series` and
   the patch files. An unreleased pull-request head gets `pr<N>-<sha7>/` with the full commit
   id as `tag=`. Make each patch as a `git diff` against the untouched upstream files
   of that tag, one patch per change.
3. Name a patch `<id>-<short-name>.patch`. The id is the experiment number, unique across
   the repo, and stays the same when the patch is ported.
4. Write a card per patch in the version folder's `README.md` (template below) and add
   the version to the model README's index.
5. Run `scripts/check-upstream.sh <version folder>`; every line must read OK.
6. Add the experiment's row to `<model>/results/README.md`: question, outcome (adopted,
   dead, blocked, open, measured), deciding numbers with units, date.

Card template:

```markdown
### E### title
- Switch:
- Files:
- Problem:
- Change:
- Keep when porting:
- Signs it is off or broken:
- Measured (date, setup):
- Upstream status:
- Written by:
```

`Written by` names who wrote the patch and who hardened or ported it, for example
"Codex; hardened by Claude".

## Writing rules for this repo

Every file here is read by other agents; write facts only.

- Keep three kinds of sentence apart. Measured: what, setup, n, date, range. Estimate:
  label it "estimate, not measured" and give the arithmetic and its inputs. Decision:
  what was chosen and the measured reason.
- Ranges over means; units on every number; the engine version a number was measured on.
- Frequencies as k/N; a partial check says how much was checked.
- "Not adopted" is not "no effect": write the n and the setup it was measured on.
- A design statement ("removes a sync") and a measured effect ("1.3 ms shorter") are two
  sentences; the second needs its own run.
- Documents describe what the code does as checked against the code or a run.
- Keep superseded numbers and add a dated correction next to them.
- One direction per sentence, in positive form. Write "On CONFLICT, stop and report."
  rather than "Don't fix a CONFLICT yourself, unless the change looks small."
- Leave out local paths, host names, private service ports and account details.

## Requirements

- bash 4 or newer and GNU patch 2.7 or newer for `apply.sh` (tested with bash 5.2 and
  patch 2.7.6).
- curl and network access to raw.githubusercontent.com for `check-upstream.sh`.
- Python 3 for the measurement scripts (tested with 3.12.3); `step_probe.py` needs
  `httpx`, `logit_diff.py` and `typev2_bench.py` use the standard library only.
- A vLLM or LMCache install at the exact version of the folder you apply. Our engine venvs run
  Python 3.12.3; LMCache 0.5.6 declares Python below 3.14.

License: Apache-2.0, the license of vLLM and LMCache; the original code keeps its
authors' copyright. The notes repo (vllm-small-batch-agent-notes) is MIT and holds numbers and
links; patch code stays here under Apache-2.0. Patches were written with AI coding agents and reviewed, tested and
measured by us; each card names who wrote it.
