# LMCache 0.5.6 for Qwen4-35B-A3B

Upstream: `LMCache/LMCache` tag `v0.5.6`. Apply order: [`series`](series). The series starts with
the five Qwen3.8-27B patches of this LMCache version, named by relative path
(`../../../qwen3.8-27b/lmcache/v0.5.6/`, cards in
[that folder](../../../qwen3.8-27b/lmcache/v0.5.6/README.md)), then adds the 15 patches here (20 in all).
`apply.sh` and `check-upstream.sh` read those paths as written; keep both model folders together.

In our production since 2026-12-05 07:47, except while [Muse Glimmer 1.5 30B](../../../muse-glimmer-1.5-30b/README.md) ran
(2026-12-19 13:33 to 12-20 06:32, and 12-20 12:09 to 12-22 01:12), with [vLLM PR #71659](../../vllm/pr71659-23ead69/README.md),
as a separate LMCache server for this model. Rig, flags and results: [model README](../../README.md).

| Patch | Switch | In production |
|---|---|---|
| E014, E030, E033, E034, E062 | as on their cards | yes |
| E041 | none | yes |
| E078 | none | yes |
| E084 | LMCACHE_MEOW_EVICT_STORED=1 | yes |
| E085 | LMCACHE_MEOW_RETRIEVE_RELOCK=1 | yes |
| E093 | LMCACHE_MEOW_OFFER_PIN=1 | yes, since 2026&#8209;12&#8209;06 |
| E101 | LMCACHE_MEOW_HIT_OFFER=1 | yes, since 2026&#8209;12&#8209;08 |
| E115l | none | yes, since 2026&#8209;12&#8209;22 |
| E115m | none | yes, since 2026&#8209;12&#8209;22 |
| E116 | LMCACHE_MEOW_TIER=1, LMCACHE_MEOW_TIER_RESERVE_GB=&lt;GB&gt; | yes, since 2026&#8209;12&#8209;22 |
| E117 | none | yes, since 2026&#8209;12&#8209;23 |
| E118 | LMCACHE_MEOW_TIER_L1_GB=&lt;GB&gt; | yes, since 2026&#8209;12&#8209;23 |
| E120e | none | yes, since 2026&#8209;12&#8209;23 |
| E120f | none | yes, since 2026&#8209;12&#8209;23 |
| E120g | none | yes, since 2026&#8209;12&#8209;23 |
| E122 | none | yes, since 2026&#8209;12&#8209;23 |

A patch whose switch is none is on when applied.

<details>
<summary><strong>Files of each patch, with defaults and conditions</strong></summary>

Files are under `lmcache/`.

- **E014, E030, E033, E034, E062**: in production: yes (`LMCACHE_MEOW_CKPT_K=16`, 4 until 2026-12-14, `L2_SYNC`, `LOCAL_SKIP`, `LOOKUP_WAIT_MS=5`, `RESERVE_FALLBACK`, `SYNC_EVICT`); files: see the Qwen3.8-27B folder
- **E041**: switch: none (with E033's `LMCACHE_MEOW_LOOKUP_WAIT_MS`); files: `integration/vllm/vllm_multi_process_adapter.py`
- **E078**: switch: none (new-API groups only); files: `integration/vllm/kv_cache_group_edits.py`, `kv_cache_groups.py`, new `meow_vllm_groups.py`, `meow_checkpoint.py`, `lmcache_mp_connector.py`
- **E084**: switch: `LMCACHE_MEOW_EVICT_STORED=1` (vLLM process); files: `integration/vllm/lmcache_mp_connector.py`, `vllm_multi_process_adapter.py`
- **E085**: switch: `LMCACHE_MEOW_RETRIEVE_RELOCK=1` (server); files: `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py`
- **E093**: switch: `LMCACHE_MEOW_OFFER_PIN=1` (vLLM process); files: `integration/vllm/lmcache_mp_connector.py`, `lmcache_mp_metadata.py`
- **E101**: switch: `LMCACHE_MEOW_HIT_OFFER=1` (vLLM process); files: `integration/vllm/lmcache_mp_connector.py`
- **E115l**: in production: since v2.4; files: `integration/vllm/lmcache_mp_metadata.py`
- **E115m**: in production: since v2.5; files: `v1/multiprocess/modules/management.py`, `v1/multiprocess/engine_module.py`, `v1/multiprocess/transfer_context/worker_transfer.py`, `integration/vllm/vllm_multi_process_adapter.py`, 5 more (card)
- **E116**: switch: server; we use 150; the caller tags the request (card); in production: since v2.5; files: new `v1/distributed/eviction_policy/meow_tier.py`, 4 more (card)
- **E117**: switch: none, needs the patch in the vLLM process and in the server; in production: since v2.6; files: new `v1/multiprocess/meow_fence.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py`, `integration/vllm/vllm_multi_process_adapter.py`, 2 more (card)
- **E118**: switch: server, with E116; we use 8; in production: since v2.6; files: `v1/distributed/eviction_policy/meow_tier.py`, `v1/distributed/l1_manager.py`, 3 more (card)
- **E120e**: in production: since v2.6; files: `integration/vllm/lmcache_mp_metadata.py`, `integration/vllm/lmcache_mp_connector.py`
- **E120f**: in production: since v2.6; files: `v1/distributed/storage_controllers/prefetch_controller.py`, `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lookup.py`
- **E120g**: in production: since v2.6; files: `v1/multiprocess/session.py`
- **E122**: switch: none, with E117; in production: since v2.6; files: `v1/multiprocess/modules/lmcache_driven_transfer.py`, `v1/multiprocess/modules/management.py`

</details>

The server as we run it, without its addresses (its switches are in the
[model README](../../README.md#production-environment-switches)):

```bash
lmcache server --chunk-size 1088 --separate-object-groups --supported-transfer-mode auto \
  --max-gpu-workers 2 --max-cpu-workers 4 --worker-registration-grace-seconds 604800 \
  --l1-size-gb 24 --l1-init-size-gb 8 \
  --eviction-policy LRU --eviction-trigger-watermark 0.68 --eviction-ratio 0.3 \
  --l2-store-policy default --l2-prefetch-policy retain --l2-prefetch-max-in-flight 24 \
  --kv-event-log-size 0 \
  --l2-adapter '{"type": "nixl_store_dynamic", "backend": "POSIX", "backend_params": {"file_path": "<folder on an NVMe disk>", "use_direct_io": "true", "max_capacity_gb": "1000"}, "eviction": {"eviction_policy": "LRU", "trigger_watermark": 0.8, "eviction_ratio": 0.15}}'
```

- `--eviction-policy LRU` and the `eviction` part of the disk adapter have to be there. Without the
  first the server does not start. Without the second the disk is never cleaned up, and once it is full
  it takes nothing more. E116 and E118 take the place of these two LRU lists.
- The disk store holds 1,000 GiB since 2026-12-16 (600 before).

The flag of the vLLM process:

```bash
--kv-transfer-config '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_load_failure_policy":"recompute","kv_connector_extra_config":{"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":<server port>}}'
```

`kv_load_failure_policy: recompute` is an upstream vLLM option; the default `fail` ends the request with
an internal error when a retrieve fails.

L1 is 24 GiB since 2026-12-12 (48 before): a full KV pool of the vLLM side (561,182 tokens) is
12.5 GiB of cached attention objects, so 24 GiB holds it with room; a key read back from the NVMe
tier costs a median 2.4 ms.

`--kv-event-log-size 0` (upstream's own option, since v2.6): by default the server keeps a log of cache
events for outside subscribers. Nobody subscribes here, and the log grows to about 3 GB of memory.
Leave the option out when a router reads those events.

Python: LMCache 0.5.6 declares `requires-python = ">=3.10,<3.14"` (0.5.7 is the first tag that
allows 3.14). We build and run it with Python 3.12.3; the series is untested on later LMCache
versions.

## How the series was made and checked (2026-12-05)

- Base: the LMCache 0.5.6 package files we run; the 12 existing files the series touches equal the
  v0.5.6 tag on GitHub byte for byte (2 files are created by the series).
- On a clean copy of that base: `apply.sh --check` CLEAN (9 of 9), apply OK. Against our
  candidate tree, 2 of 14 changed files differ, in three comment lines where review-finding
  labels were removed.
- `check-upstream.sh qwen4-35b-a3b/lmcache/v0.5.6` on 2026-12-05: 9 of 9 OK.
- 2026-12-23: patches 10–20 from the commits between that series and our v2.6 production tree,
  regrouped so that a feature and its later repairs are one patch. Our test files are not published.
  - The 11 patches change the 9-patch state exactly as the commits changed our tree, apart from 7
    lines of comments and docstrings that named lab labels or our own set-up.
  - Check on a clean v0.5.6: `apply.sh --check` CLEAN (20 of 20), apply OK, then APPLIED. Of the 863
    files under `lmcache/` 860 equal our v2.6 production tree byte for byte; 3 differ in comments and
    docstrings only. `check-upstream.sh` 20 of 20 OK.
  - CPU tests on the applied tree: 88 unit tests passed, and the scripts for E030, E033, E034, E078,
    E115m and E116 passed (real server process or real disk adapter, no GPU). The two scripts for E033
    and E034 build a controller by hand and needed one field that E120f added.
  - Not run from this folder's files: everything that needs a GPU, among it the tests of E117 and E122
    with a real engine. The results on the cards come from our own builds of the same code.

## Cards

### E041 Stop the lookup wait loop at the first None status reply
- Switch: none; acts when E033's `LMCACHE_MEOW_LOOKUP_WAIT_MS` is above 0.
- Files: `integration/vllm/vllm_multi_process_adapter.py`.
- Problem: with E033's wait budget, `check_lookup_result` kept polling after the server had
  answered that it has no status for the lookup, repeating RPCs and waits.
- Change: the loop ends at the first None status reply.
- Measured: not measured on its own; the Qwen3.8-27B page lists E041 as not part of its v2 set.
- Written by: Claude.

### E078 LMCache for vLLM's new KV cache group API
- Switch: none. Old-API groups (Qwen3.8-27B on vLLM 0.33.0) take the unchanged code path.
- Files: `integration/vllm/kv_cache_group_edits.py`, `kv_cache_groups.py`, new `meow_vllm_groups.py`,
  `meow_checkpoint.py`, `lmcache_mp_connector.py`.
- Problem: PR #71659 describes cache groups through a new `KVCacheGroup` API (manager config,
  several specs per group). Qwen4-35B-A3B has GDN state, PLE state, QSA main KV, a QSA raw-key
  ring, an indexer cache and the MTP layer's KV; LMCache 0.5.6 cannot register them.
- Change: groups are classified by manager: a prefix-caching Mamba manager is a one-block
  recurrent window (GDN, PLE), a circular buffer or a non-transferable group is scratch (not
  stored), the rest is attention (views permuted to LMCache's layout). E014's checkpoint roles
  follow the same classes. State stores take the exact block of each retained boundary state from
  the offers vLLM puts in the scheduler output, instead of reading the block table by position.
- Keep when porting: depends on the PR's API; recheck when the PR changes or merges.
- Measured (2026-12-05, chunk 1088, retention 4352, two rounds): full load cached 4,352 of 4,352
  tokens, generated tokens identical (32 of 32), KL max 2.1e-5 and 1.1e-4 against a recompute.
- Written by: Claude.

### E084 Report stored GDN/PLE state blocks to vLLM
- Switch: `LMCACHE_MEOW_EVICT_STORED=1` in the vLLM process (scheduler-side connector).
- Files: `integration/vllm/lmcache_mp_connector.py`, `vllm_multi_process_adapter.py`.
- Change: per store operation the connector records which state blocks it reads, keeps per-op
  receipts from the workers, and reports a block to vLLM only when every store op that read it is
  confirmed; failed or unconfirmed ops report nothing. The vLLM side is
  [E084](../../vllm/pr71659-23ead69/README.md) B3.
- Signs it is off or broken: the connector's `E084 stats {...}` log line (in the vLLM process) is
  missing or shows `'stored': 0` while chunks are stored.
- Measured: see vLLM E084; in the merged run the counters read recorded 1,856, stored 1,848,
  failed 0 (fill test log).
- Written by: Claude; outside review by DeepSeek V4.1 Flash and GLM 5.3 before merge.

### E085 RETRIEVE relocks keys below the E033 local-skip floor
- Switch: `LMCACHE_MEOW_RETRIEVE_RELOCK=1` (server).
- Files: `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py`.
- Problem: with E033 a lookup sent while vLLM still held the prefix returns the read locks of
  those chunks at once. If vLLM's local blocks are evicted before the request is admitted, the
  retrieve starts below that floor, finds the keys unlocked and fails ("Some keys not found during
  retrieve!"); with vLLM's default failure policy the request ends with an internal error.
- Change: the retrieve takes its own read lock on such keys while they are still in L1 and
  releases exactly those keys.
- Measured (2026-12-05, 6 agents × 140,000-token prefixes × 6 rounds = 36 concurrent restores,
  one run per arm): upstream 2 of 36 requests failed (server "keys not found" 4, vLLM retrieve
  errors 4, internal errors 2); with E085 and `kv_load_failure_policy: recompute` 0 of 36, and 0 of
  36 again in the merged run.
- Written by: Claude.

## Cards: patches 10–20 (added 2026-12-23)

E093 and E101 have run in production since 2026-12-06 and 2026-12-08; they were missing here. The
others came with v2.4 to v2.6 of this model's build ([versions](../../README.md)).

**Small test engine** on these cards means four layers of this model on one RTX 3090, with a real
LMCache server.

### E093 A recurrent state is stored only from a block that is held for it
- Switch: `LMCACHE_MEOW_OFFER_PIN=1` in the vLLM process (unset = as before). Needs E084's
  `LMCACHE_MEOW_EVICT_STORED=1` to give blocks back early. The vLLM patch E106h needs it for
  `VLLM_MEOW_KV_B4_FREE=1`.
- Files: `integration/vllm/lmcache_mp_connector.py`, `lmcache_mp_metadata.py`.
- Problem: a cached chat went on with garbage. LMCache sometimes stored the recurrent state of a
  prompt's last chunk many steps late. By then vLLM had given the block to another request, so that
  one's data went to the disk under the first one's key.
- Change:
  - A store takes states only from the offers of the scheduler pass that made them. A position whose
    state is missing in one group is left out in all.
  - Every state block that a store reads is held until all writers have reported, or the request has
    finished sending.
  - The last full chunk of a prompt is stored in the step that computes it.
- In production: garbage answers on 2026-12-04 (the 27B, same cause) and 2026-12-06. The switch is on
  since 2026-12-06 20:26.
- Checked with the real scheduler and connector on the CPU: with the switch off 40 random chats
  stored 28 foreign states, with it on 3,600 chats stored none.
- Signs it is off or broken: once a minute at most `E093 stats e078=... e093=...`. `expired` counts
  states that came too late and were left out. The line comes only with E084 on at both ends
  (`LMCACHE_MEOW_EVICT_STORED=1` and `VLLM_MEOW_KV_EVICT_STORED=1`).
- At the next upstream version: upstream bounds a store by the engine's computed count
  (LMCache #5911) and has its own receipts (#7337). Look whether it also holds the state blocks.
- Upstream status: the cause was reported in a comment on LMCache #6778; the patch was not proposed.
- Written by: Claude.

### E101 A request offers the state at the end of its cached prefix, too
- Switch: `LMCACHE_MEOW_HIT_OFFER=1` in the vLLM process (unset = as before).
- Files: `integration/vllm/lmcache_mp_connector.py`.
- Problem: vLLM offers only states that a request makes itself. A short turn that started from vLLM's
  own cache stored its last chunk without a state, and the turn after it came back from LMCache one
  or two chunks short.
- Change: a request whose cached prefix ends on a chunk boundary offers the state it started from,
  once.
- Measured on 2× RTX 3090, 2026-12-08: chats of this kind came back 1,088 or 2,176 tokens short in 4 of 4
  cases with the switch off and in full in 3 of 3 with it on. In a batch run of 3,475 requests the
  case had cost 1.7% of all computed prompt tokens.
- Checked: answers after such a restore differ from the ones without it no more than two equal
  requests do. The stored states were not compared byte by byte.
- Signs it is off or broken: `hit_offers` in the `E093 stats` line stays away.
- Upstream status: not proposed.
- Written by: Claude.

### E115l A request with pictures copies its token ids as one block
- Switch: none.
- Files: `integration/vllm/lmcache_mp_metadata.py`.
- Problem: for a chat with pictures the connector copied all token ids one by one on the scheduler's
  thread. All requests wait for that thread.
- Change: one copy of the whole array, same values.
- Measured: 16.7 ms before and 1.6 ms after for a turn of 79,000 tokens (CPU).
- Upstream status: not proposed.
- Written by: Claude.

### E115m The engine notices a server that came back, and waits for none that is gone
- Switch: none.
- Files: `v1/multiprocess/modules/management.py`, `v1/multiprocess/engine_module.py`, the
  `touch_instance` of four more modules, `v1/multiprocess/transfer_context/worker_transfer.py`,
  `integration/vllm/vllm_multi_process_adapter.py`, `integration/vllm/lmcache_mp_connector.py`.
- Problem:
  1. The LMCache server was restarted and was back within 10 s. The engine never noticed. Every store
     and load was refused until the engine was restarted, too.
  2. The server died while stores were under way. The next preemption stopped the whole engine for up
     to 300 s.
- Change:
  1. The server answers the PING of a worker it does not know with "no" once. The worker registers
     again on its own.
  2. The wait has one deadline for all stores and ends when the heartbeat finds the server gone.
- Measured on the small test engine, server killed and started again: 0 of 20,000 tokens came from the
  store before, for good; 19,584 with the patch, 26 s after the kill.
- Signs it is off or broken: the server logs `Rejecting STORE for unregistered GPU instance ID` again
  and again. With the patch: `Instance N is not registered; answering its PING with False once`, and
  a new registration within 30 s.
- Take it together with E117. A server that only hangs counts as gone here, too; the engine no longer
  waits for its stores, and without E117 it can finish them from blocks that belong to another prompt.
- At the next upstream version: look at what the server's PING says to an unknown worker.
- Upstream status: not reported.
- Written by: Claude.

### E116 The disk keeps your agents' conversations longest
- Switch: `LMCACHE_MEOW_TIER=1` on the server (unset = upstream's LRU).
  `LMCACHE_MEOW_TIER_RESERVE_GB=<GB>` (default 150), `LMCACHE_MEOW_TIER_SAVE_S=<seconds>` (default 60).
  It acts only when the disk adapter has `"eviction": {"eviction_policy": "LRU"}` (command above);
  otherwise the switch does nothing and no line says so.
- Each request of an agent has to carry the tag, as a number:
  `"kv_transfer_params": {"lmcache.meow_tier": 0}`. If callers you do not trust reach the engine, take
  the field out of their requests.
- Files: new `v1/distributed/eviction_policy/meow_tier.py`,
  `v1/distributed/storage_controllers/eviction_controller.py`, `v1/distributed/storage_manager.py`,
  `v1/distributed/l2_adapters/nixl_store_dynamic_l2_adapter.py`, `v1/multiprocess/modules/lookup.py`.
- Problem: the disk has one list for everybody. A few hours of batch work pushed an agent's
  conversation out, and its next turn read 138,727 tokens again: 27.9 s to the first text. Three more
  faults made it worse. Only a read from the disk counted as a use, a restart forgot the order, and
  the beginning of a prompt went first, which makes the rest useless.
- Change:
  - The conversations that tagged requests used last, up to the reserve, go only when nothing else is
    left. Everything else goes by last use. The reserve is no partition: batch work may fill it while
    agents leave it empty.
  - A lookup and the end of a request count as a use of the whole conversation. Its end goes first.
  - Order and class are saved in `meow-order.jsonl` in the disk folder and survive a restart. That needs
    the adapter `nixl_store_dynamic` and E030's `LMCACHE_MEOW_L2_SYNC=1`.
  - Files from before the first start with the switch count as batch work until a tagged request uses
    them.
  - Also with the switch off: a file that cannot be removed no longer stops eviction for good, and a
    key that is stored again during an eviction is not forgotten.
- Simulated: a replay of 88,944 recorded requests of one week. A long re-read is a turn that has to read
  10,000 tokens or more again.

| Policy | Agents: long re-reads | Agents: tokens read again, M | Batch: tokens read again, M |
|---|---:|---:|---:|
| one LRU list | 33 | 2.31 | 0.50 |
| uses counted, order kept, end first | 24 | 1.68 | 0.48 |
| the same, 50 GB kept | 20 | 1.47 | 0.48 |
| the same, 100 GB kept | 9 | 0.73 | 0.48 |
| the same, 150 GB kept | 7 | 0.52 | 0.48 |
| the same, 200 GB kept | 7 | 0.50 | 0.48 |

- In production: the first two clean-ups on 2026-12-22 removed 128.9 GB each, all of it batch work.
- Cost: an eviction pass over 49,251 files took 2.2 s, and the longest wait of a small request during
  it was 31 ms (21 without the switch).
- Signs it is off or broken: at start `E116 LMCACHE_MEOW_TIER=1: L2 evicts by class, 150 GB kept for
  tagged requests`. The server's `/status` has `meow_tier` under the L2 eviction controller;
  `owner_uses` grows with every turn of an agent. `E116: order file not saved` needs a look at the
  disk.
- The stored files do not change. You can go back to a server without the patch at any time.
- At the next upstream version: look for a policy that knows classes of callers and keeps its order
  over a restart. `IsolatedLRU` with quotas per salt is no substitute: its quotas are lost at a
  restart, and a salt changes every key.
- Upstream status: not proposed.
- Written by: Claude.

### E117 A server that hung cannot write over another prompt
- Switch: none. Engine and server need the patch and the same `/dev/shm` (two containers: a shared one);
  otherwise everything is as before, and the server does not say so.
- Files: new `v1/multiprocess/meow_fence.py`, `v1/multiprocess/modules/lmcache_driven_transfer.py`,
  `v1/multiprocess/custom_types.py`, `v1/distributed/storage_manager.py`,
  `integration/vllm/vllm_multi_process_adapter.py`.
- Problem: the server stands still for longer than the heartbeat waits (memory is swapped out, the disk
  hangs) and then goes on. The engine has given its transfers up and the blocks to other requests.
  1. A late store puts another prompt's state under the old key. Nothing reports it, and the next chat
     that loads it gets wrong answers.
  2. A late load writes into blocks of another prompt.
  3. An engine that is killed in the middle of a step leaves the server waiting on the card for ever.
     The next engine cannot register.
- Change: the worker keeps one number in shared memory, "what I sent before this time is void".
  - The server throws a void store away, and looks again right before a load writes.
  - The worker keeps the blocks of a void load until the server is back, or its process is gone, or
    120 s have passed.
  - The server waits for a step of the engine in its own thread and sees when the engine has ended.
- Measured on the small test engine: after a stand-still of 99 s 59 of 59 late objects held another
  prompt's state. With the patch (8 runs, stand-stills of 34 to 45 s) the server refused 13 or 14 late
  transfers a run, and none of the 11 objects that it still wrote was wrong. Never seen in production.
- Cost: a load that comes while the engine computes a step ends about 2 ms (24 chunks) to 4 ms (200
  chunks) later. With an idle card nothing is slower.
- Limit: a server that stands still for more than 120 s when a load is already queued on the card can
  still write late.
- Signs it is off or broken: `E117: no shared memory for the fence` (it works as before then). `left
  alone` or `not filed` in the server's log although nobody called the server unhealthy.
- At the next upstream version: look at whether `get_finished` still drops transfers at once when the
  server is unhealthy.
- Upstream status: not reported.
- Written by: Claude; a second Claude session that had not written it reviewed it, and its repairs are
  in the patch.

### E118 The memory tier keeps them, too
- Switch: `LMCACHE_MEOW_TIER_L1_GB=<GB>` on the server (0 or unset = the configured policy; we use 8 of
  24 GiB). Needs `LMCACHE_MEOW_TIER=1`, the tag of E116 and `--eviction-policy LRU`.
  `LMCACHE_MEOW_TIER_L1_MIN=<minutes>` (default 30).
- Keep it well below the mark at which the memory is cleaned up (ours: 0.68 of 24 GiB), and set E034's
  `LMCACHE_MEOW_SYNC_EVICT=1`. The regular clean-up never touches the reserve, so one that is too large
  leaves no room for anybody else.
- Files: `v1/distributed/eviction_policy/meow_tier.py`, `v1/distributed/l1_manager.py`,
  `v1/distributed/internal_api.py`, `v1/distributed/storage_manager.py`,
  `v1/distributed/storage_controllers/eviction_controller.py`.
- Problem: all data passes through memory. Beside batch work an agent's conversation was gone from it
  between two turns and had to come from the disk.
- Change: the newest GB that tagged requests used in the last 30 minutes stay in memory. The regular
  clean-up leaves them alone. An allocation that fails (E034) may take them.
- Measured on 2× RTX 3090 (2026-12-22, the test on the
  [E119 card](../../vllm/pr71659-23ead69/README.md), E119 off): the agent's 22 turns read 2,506 chunks
  from the disk with v2.5 and 0 with v2.6. Its first text came after 940 and 665 ms (median).
- Simulated, a week of 92,124 requests: agents read 146 GB from the disk in place of 313, batch work
  3,710 in place of 3,463.
- Signs it is off or broken: at start `E118 LMCACHE_MEOW_TIER_L1_GB=8: L1 evicts by class`. In `/status`
  `meow_tier` under the L1 eviction controller is `null` when it is off.
- At the next upstream version: as E116.
- Upstream status: not proposed.
- Written by: Claude; reviewed like E117.

### E120e A wrong cache parameter does not end the engine
- Switch: none.
- Files: `integration/vllm/lmcache_mp_metadata.py`, `integration/vllm/lmcache_mp_connector.py`.
- Problem: any caller could end the engine for everybody with one field in `kv_transfer_params`: a text
  in `lmcache.max_offload_tokens`, or `cached_token_stats` when the caller left before its lookup.
- Change: the wrong value is left out; the missing numbers are reported as zero.
- Checked: unit tests, which fail without the change.
- Upstream: backports of LMCache #7105 (`997cb62a`, without its `lmcache.hint.*` part) and #6076
  (`b8f62f71`). Drop them with a base that has them.
- Written by: Claude.

### E120f A caller that leaves gives its cache locks back
- Switch: none.
- Files: `v1/distributed/storage_controllers/prefetch_controller.py`,
  `v1/distributed/storage_manager.py`, `v1/multiprocess/modules/lookup.py`.
- Problem: a caller left while its prompt was looked up or loaded. Its chunks stayed locked in memory
  for 300 s, and the lookup's entry stayed for good.
- Change: both are given back when the request ends.
- Limit: a request whose lookup was read, but which never got room in the engine, still keeps its locks
  for 300 s. Upstream has this, too.
- Checked: 5 of 6 unit tests fail without the change.
- Upstream: backport of LMCache #7007 (`cd4984b6`), different in one function because of E033. Drop it
  with a base that has it.
- Written by: Claude.

### E120g A late store does not cost the other card its chunk
- Switch: none.
- Files: `v1/multiprocess/session.py`.
- Problem: with two cards both send the stores of one request. An older store of one card cut the
  request's token list back while the other card's store was being filed. That store failed, and a
  chunk with one half missing is of no use.
- Change: a shorter list does not replace a longer one with the same beginning.
- Checked: a unit test, which fails without the change.
- Upstream: backport of LMCache #7532 (`a0f363f1`). Drop it with a base that has it.
- Written by: Claude.

### E122 A killed engine's card memory is free within seconds
- Switch: none. Needs E117 on both sides.
- Files: `v1/multiprocess/modules/lmcache_driven_transfer.py`, `v1/multiprocess/modules/management.py`.
- Problem: the server holds the engine's KV cache through a shared handle. After a kill or a crash it
  held 6.9 GiB on each card for 120 to 150 s. The next engine starts after about 30 s, finds too
  little memory and fails.
- Change: the server looks every 5 s whether the engine's process has ended, and gives the memory back
  when its transfers are done.
- Measured on one RTX 3090: 534 MiB still held 20 s after the kill without the patch, 0 within 7 s with
  it. An engine that only stood still for 13 s kept its memory.
- In production: one restart on 2026-12-22 took 210 s because of this; the usual time is 115 to 130 s.
- Signs it is off or broken: `E122: the process of GPU instance N has ended` while that engine is
  alive.
- At the next upstream version: look at how the reaper decides that a worker is gone.
- Upstream status: not reported.
- Written by: Claude.
